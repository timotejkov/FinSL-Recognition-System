"""Recognising signs in a stream of landmark frames.

A stream is a sequence of (time in ms, landmark points) frames from a camera, a video or
a saved session. Three recognisers read one, all with the same ``feed``/``end`` methods:

- :class:`TagRecogniser`: a tagger model marks where signs are and the classifier names
  each one. This is what the library (:mod:`finsl.recognizer`) and the demo use.
- :class:`Spotter`: for a model trained with a "no sign" class, which finds signs itself.
- :class:`Recogniser`: cuts signs by where the hands rest. Only works when the hands rest
  outside the signing space between signs.

The stretch of a sign goes through the same steps as a test clip in training (see
:func:`finsl.model.train.live_view`).

The module also holds what every reader of a camera needs: :func:`open_camera`,
:func:`frames`, :func:`frame_points`, :func:`save_stream` and :func:`replay`.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .data.glosses import sign_name
from .errors import ConfigError, DataFormatError, InputMissingError
from .model import features
from .model.letters import LetterModel
from .model.segment import L_SHOULDER, POSE, R_SHOULDER, WRISTS, Segment, Segmenter
from .model.spot import Decoder, Detection, by_sign, sign_numbers, window_scores
from .model.tagger import MIN_SIGNING, Cutter, Tagger, TagStream
from .model.train import SignModel

HANDS = ("auto", "right", "left")
# The stream of a logged session is saved this often, not only at the end: a session
# that ends by closing the terminal leaves no chance to save then.
STREAM_SAVED_MS = 30_000


def open_camera(camera: int) -> Any:
    """Open a camera at 1280x720 and return the ``cv2.VideoCapture``."""
    import cv2

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise InputMissingError(
            f"camera {camera} cannot be opened (on macOS, allow the terminal to use the "
            "camera in System Settings > Privacy & Security > Camera)"
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def frames(cap: Any, live: bool) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (t_ms, BGR frame) from an open capture, with strictly increasing times.

    Args:
        cap: An open ``cv2.VideoCapture``.
        live: True for a camera (times come from the clock), False for a video file
            (times come from the file).
    """
    import cv2

    t0, last = time.perf_counter(), -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        t = (time.perf_counter() - t0) * 1000 if live else cap.get(cv2.CAP_PROP_POS_MSEC)
        last = max(int(t), last + 1)
        yield last, bgr


def camera_rate(cap: Any, count: int = 15) -> dict[str, Any]:  # pragma: no cover
    """The picture size of an open camera and the frame rate it delivers now, measured
    over a few frames: cameras give fewer frames in poor light than they are set to."""
    t0, size = time.perf_counter(), [0, 0]
    for _ in range(count):
        ok, bgr = cap.read()
        if ok:
            size = [int(bgr.shape[1]), int(bgr.shape[0])]
    return {"picture": size, "fps": round(count / (time.perf_counter() - t0), 1)}


def frame_points(parts: dict[str, np.ndarray], aspect: float) -> np.ndarray:
    """One frame of backend output as stored features: (N_POINTS, 2), x in image heights."""
    raw = features.RawFrames(
        t_ms=np.zeros(1, np.int64),
        pose=parts["pose"][None],
        face=parts["face"][None],
        left_hand=parts["left_hand"][None],
        right_hand=parts["right_hand"][None],
    )
    pts = features.select_points(raw)[0]
    pts[:, 0] *= np.float32(aspect)
    return pts


def framing_problem(points: np.ndarray) -> str | None:
    """Say what is wrong with where the signer is in the picture.

    Only a warning: nothing waits for it to be fixed. Hands that sign below the edge of
    the picture cannot be read, however signs are found.

    Returns:
        An instruction to the signer, or None when the head, the shoulders and the space
        in front of the chest are all in the picture.
    """
    ls, rs = points[L_SHOULDER], points[R_SHOULDER]
    if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
        return "nobody in the picture: your shoulders must be visible"
    nose = points[POSE]
    if not np.isfinite(nose).all() or nose[1] < 0:
        return "your head is out of the picture: move back"
    # Signs reach down to about 1.2 shoulder widths below the shoulders.
    if (ls[1] + rs[1]) / 2 + 1.2 * np.linalg.norm(ls - rs) > 1:
        return "too close: your hands leave the picture when you sign, move back"
    return None


def best_variants(
    model: SignModel | LetterModel, probs: np.ndarray, n: int
) -> list[tuple[int, float]]:
    """The ``n`` likeliest signs for a cut.

    Args:
        model: The model that named the cut.
        probs: The probability of every class of the model.
        n: How many signs to return.

    Returns:
        ``(class index, probability)`` per sign: the class of the sign's likeliest
        variant and the probability of all its variants together
        (:func:`finsl.model.spot.by_sign`).
    """
    return by_sign(probs, list(range(len(model.glosses))), sign_numbers(model.glosses))[:n]


@dataclass
class Recogniser:
    """Segments the stream and classifies each sign."""

    model: SignModel
    hand: str = "right"
    min_confidence: float = 0.5
    prior_correction: bool = True
    # A sign needs a detected hand in at least this share of its frames.
    min_hand_share: float = 0.5
    top: int = 3
    segmenter: Segmenter = field(default_factory=Segmenter)
    last_segment: Segment | None = field(default=None, init=False, repr=False)
    hint = "make a sign, then bring your hands back to rest"

    def __post_init__(self) -> None:
        if self.hand not in HANDS:
            raise ConfigError(f"hand must be one of {HANDS}, not {self.hand!r}")

    @property
    def signing(self) -> bool:
        return self.segmenter.signing

    @property
    def ignored(self) -> str:
        return self.segmenter.ignored

    @property
    def doing(self) -> str:
        return "following your sign" if self.signing else "ready"

    def frame_size(self, aspect: float) -> None:
        self.segmenter.aspect = aspect

    def trace(self, t_ms: int, points: np.ndarray, problem: str | None) -> dict[str, Any]:
        return trace_row(t_ms, points, self.segmenter, problem)

    def feed(self, t_ms: int, points: np.ndarray) -> list[tuple[str, float]] | None:
        """Add a frame. When it completes a sign, returns (gloss, probability) of the best
        signs (see :meth:`classify`); show them only if :meth:`confident`."""
        return self._result(self.segmenter.feed(t_ms, points))

    def end(self) -> list[tuple[str, float]] | None:
        """The input ended: classify the sign in progress, if any."""
        return self._result(self.segmenter.end())

    def _result(self, seg: Segment | None) -> list[tuple[str, float]] | None:
        if seg is None:
            return None
        self.last_segment = seg
        return self.classify(seg)

    def classify(self, seg: Segment) -> list[tuple[str, float]]:
        """The best signs for a segment, best first; empty when it cannot be classified
        (no hand detected in most of it, or no shoulders)."""
        fps = self.model.fps
        clip = features.resample(seg.points, seg.t_ms, fps)
        t0 = int(seg.t_ms[0])
        s0 = int((seg.start_ms - t0) * fps / 1000.0)
        s1 = min(len(clip), int((seg.end_ms - t0) * fps / 1000.0) + 1)
        wrists = [features.SLICES["right_hand"].start, features.SLICES["left_hand"].start]
        hand = np.isfinite(clip[s0:s1, wrists, 0]).any(axis=1)
        if s1 <= s0 or hand.mean() < self.min_hand_share:
            return []
        # Left-handed signers are mirrored as left-hand tokens are in training. "auto" is
        # the rule used for dictionary clips: the hand that moves more is the dominant one.
        mirrored = {"auto": None, "right": False, "left": True}[self.hand]
        probs = self.model.classify(clip, (s0, s1), mirrored, self.prior_correction)
        if probs is None:
            return []
        return [(self.model.glosses[i], p) for i, p in best_variants(self.model, probs, self.top)]

    def confident(self, result: list[tuple[str, float]]) -> bool:
        """Whether a result is sure enough to show."""
        return bool(result) and result[0][1] >= self.min_confidence


@dataclass
class Spotter:
    """Finds the signs in the stream itself, with a model that has a "no sign" class: every
    ``step_ms`` the stretches that end at the newest frame are classified
    (:func:`finsl.model.spot.window_scores`), and a sign is reported when it has led with
    at least ``min_confidence`` for a few steps and then stops leading."""

    model: SignModel
    hand: str = "right"
    min_confidence: float = 0.5
    prior_correction: bool = True
    top: int = 3
    step_ms: int = 120
    last_segment: Segment | None = field(default=None, init=False, repr=False)
    doing: str = field(default="watching", init=False)  # what the newest stretch looks like
    _decoder: Decoder = field(init=False, repr=False)
    _frames: deque[tuple[int, np.ndarray]] = field(default_factory=deque, init=False, repr=False)
    _stepped: int | None = field(default=None, init=False, repr=False)
    _row: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _left: list[Detection] | None = field(default=None, init=False, repr=False)
    hint = "make a sign"
    ignored = ""
    keep_ms = 10000  # frames kept, to save the stretch of a sign once it is reported

    def __post_init__(self) -> None:
        if self.hand not in HANDS:
            raise ConfigError(f"hand must be one of {HANDS}, not {self.hand!r}")
        if not self.model.background:
            raise ConfigError('this model has no "no sign" class: it cannot find signs itself')
        self._decoder = Decoder(self.min_confidence, frame=1000.0 / self.model.fps)

    @property
    def signing(self) -> bool:
        return self._decoder.leading is not None

    def frame_size(self, aspect: float) -> None:
        pass

    def feed(self, t_ms: int, points: np.ndarray) -> list[tuple[str, float]] | None:
        """Add a frame. Returns (gloss, probability) of the best signs when a sign has just
        ended, as :meth:`Recogniser.feed` does."""
        self._row = None
        self._frames.append((t_ms, points))
        while self._frames[0][0] < t_ms - self.keep_ms:
            self._frames.popleft()
        if self._stepped is not None and t_ms - self._stepped < self.step_ms:
            return None
        self._stepped = t_ms
        fps = self.model.fps
        since = t_ms - (max(self.model.spot_lengths) + 1) * 1000.0 / fps
        recent = [(t, p) for t, p in self._frames if t >= since]
        clip = features.resample(
            np.stack([p for _, p in recent]), np.array([t for t, _ in recent], np.int64), fps
        )
        scores, lengths = window_scores(
            self.model,
            clip,
            [len(clip)],
            mirrored={"auto": None, "right": False, "left": True}[self.hand],
            prior_correction=self.prior_correction,
        )
        best = int(np.argmax(scores[0]))
        p, gloss = float(scores[0][best]), self.model.glosses[best]
        # Below a fifth, the name of the likeliest sign would only be noise on the screen.
        self.doing = f"{gloss}? {p:.0%}" if p >= 0.2 else "no sign"
        self._row = {"t": t_ms, "top": gloss, "p": round(p, 3)}
        return self._result(self._decoder.step(t_ms, scores[0], lengths[0]))

    def end(self) -> list[tuple[str, float]] | None:
        """The input ended: a sign not yet reported; call again until None, as two may be
        left (one held back and one in progress)."""
        if self._left is None:
            self._left = self._decoder.end()
        return self._result(self._left.pop(0)) if self._left else None

    def _result(self, found: Detection | None) -> list[tuple[str, float]] | None:
        if found is None:
            return None
        frames = [(t, p) for t, p in self._frames if found.start <= t <= found.at]
        if frames:
            self.last_segment = Segment(
                np.array([t for t, _ in frames], np.int64),
                np.stack([p for _, p in frames]),
                frames[0][0],
                frames[-1][0],
            )
        order = np.argsort(-found.scores)[: self.top]
        return [(self.model.glosses[i], float(found.scores[i])) for i in order]

    def confident(self, result: list[tuple[str, float]]) -> bool:
        return bool(result)  # only signs with min_confidence are reported at all

    def trace(self, t_ms: int, points: np.ndarray, problem: str | None) -> dict[str, Any] | None:
        """For ``trace.jsonl``: what the model made of the stream at each step."""
        return None if self._row is None else {**self._row, "problem": problem}


@dataclass
class TagRecogniser:
    """Cuts the stream with a tagger and names each cut with the classifier.

    The tagger (:mod:`finsl.model.tagger`) marks for every frame whether a sign begins,
    continues, or there is none. Each marked stretch is a cut, and the classifier names
    it, as :func:`finsl.model.spot.spot_segments` does for a recording. With a letter
    model in place of the sign model, the cuts are named as letters.

    A sign is reported about a third of a second after it ends. When the tagger cuts one
    sign in two, the sign is reported once, at its first part and with that part's
    probability, even if the two parts lead with different variants.

    The model has a class for every variant of a sign. A result lists signs, each by the
    gloss of its likeliest variant with the probability of all its variants together
    (:func:`best_variants`). ``min_confidence`` is compared with that probability.
    """

    model: SignModel | LetterModel
    tagger: Tagger
    hand: str = "right"
    min_confidence: float = 0.5
    prior_correction: bool = True
    min_hand_share: float = 0.5
    top: int = 3
    context: int = 5  # frames kept around a cut, as around corpus tokens in a store
    single: bool = False  # signs come one at a time with a pause between (Tagger.cutting)
    # A frame belongs to a sign when the tagger's probability of a sign is above this.
    min_signing: float = MIN_SIGNING
    last_segment: Segment | None = field(default=None, init=False, repr=False)
    _tags: TagStream = field(init=False, repr=False)
    _cutter: Cutter = field(init=False, repr=False)
    # The stream at the tagger's frame rate: the frames kept and the index of the first.
    _clip: deque[np.ndarray] = field(default_factory=deque, init=False, repr=False)
    _first: int = field(default=0, init=False, repr=False)
    _t0: int = field(default=0, init=False, repr=False)
    _due: float | None = field(default=None, init=False, repr=False)  # next frame instant
    _held: np.ndarray | None = field(default=None, init=False, repr=False)
    _newest: int = field(default=0, init=False, repr=False)  # time of the held frame
    _row: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _left: list[list[tuple[str, float]]] | None = field(default=None, init=False, repr=False)
    # The sign last reported with confidence and the frame at which its cut ended.
    _said: tuple[str, int] | None = field(default=None, init=False, repr=False)
    last_cut: tuple[int, int] | None = field(default=None, init=False, repr=False)
    # Every cut of the tagger since take_cuts: first and last ms, and the probability of
    # every sign for it.
    _cuts: deque[tuple[int, int, np.ndarray | None]] = field(
        default_factory=lambda: deque(maxlen=64), init=False, repr=False
    )
    hint = "make a sign"
    ignored = ""
    keep = 500  # frames kept; a longer cut is classified on its last part

    def __post_init__(self) -> None:
        if self.hand not in HANDS:
            raise ConfigError(f"hand must be one of {HANDS}, not {self.hand!r}")
        if self.tagger.fps != self.model.fps:
            raise ConfigError("the tagger and the model were trained at different frame rates")
        if not 0 < self.min_signing < 1:
            raise ConfigError("min_signing must be between 0 and 1")
        begin, pause = self.tagger.cutting(self.single)
        self._tags = TagStream(self.tagger)
        self._cutter = Cutter(begin, pause=pause, min_signing=self.min_signing)

    @property
    def signing(self) -> bool:
        return self._cutter.signing

    @property
    def doing(self) -> str:
        if self._cutter.pausing:  # hands at rest, the pause that ends a single sign
            return "sign ended, naming it"
        return "following your sign" if self.signing else "no sign"

    def frame_size(self, aspect: float) -> None:
        pass

    def feed(self, t_ms: int, points: np.ndarray) -> list[tuple[str, float]] | None:
        """Add a camera frame. Returns (gloss, probability) of the best signs for a sign
        that has just ended, as :meth:`Recogniser.feed` does."""
        self._row = None
        if self._due is None:
            self._t0, self._due = t_ms, float(t_ms)
        # The stream at the tagger's frame rate, as features.resample makes it: at each
        # instant the newest camera frame at or before it.
        results = []
        while self._due < t_ms:
            assert self._held is not None
            results.append(self._frame(self._held))
            self._due += 1000.0 / self.model.fps
        self._held, self._newest = points, t_ms
        found = [r for r in results if r is not None]
        return found[-1] if found else None

    def end(self) -> list[tuple[str, float]] | None:
        """The input ended: a sign not yet reported; call again until None."""
        if self._left is None:
            # The newest camera frame is a frame of the stream only if its instant has come.
            due = self._held is not None and self._due is not None and self._due <= self._newest
            last = self._frame(self._held) if due and self._held is not None else None
            cuts = [self._classify(c) for c in self._cutter.end()]
            self._left = [r for r in (last, *cuts) if r is not None]
        return self._left.pop(0) if self._left else None

    def _frame(self, points: np.ndarray) -> list[tuple[str, float]] | None:
        self._clip.append(points)
        if len(self._clip) > self.keep:
            self._clip.popleft()
            self._first += 1
        probs = self._tags.step(points)
        if probs is None:
            return None
        t = self._t0 + (self._first + len(self._clip) - 1) * 1000.0 / self.model.fps
        self._row = {"t": int(t), "tags": [round(float(p), 3) for p in probs]}
        cut = self._cutter.step(probs)
        return self._classify(cut) if cut is not None else None

    def name(self, first: int, end: int) -> list[tuple[str, float]] | None:
        """What the classifier makes of the frames [first, end) of the stream taken as one
        sign, as far as they are still held; None without hands. For the guided test, which
        knows that the parts cut between two pauses are one sign."""
        named = self._named((max(first, self._first), end))
        return None if named is None else named[1]

    def _named(
        self, cut: tuple[int, int]
    ) -> tuple[Segment, list[tuple[str, float]], np.ndarray] | None:
        """The frames [first, end) of the stream with a little context, the best signs for
        them (each by the gloss of its likeliest variant) and the probability of every
        class of the model; None for a cut without hands."""
        lo = max(self._first, cut[0] - self.context)
        hi = min(self._first + len(self._clip), cut[1] + self.context)
        clip = np.stack([self._clip[i - self._first] for i in range(lo, hi)])
        s0, s1 = max(cut[0], lo) - lo, cut[1] - lo
        ms = 1000.0 / self.model.fps
        segment = Segment(
            (self._t0 + np.arange(lo, hi) * ms).astype(np.int64),
            clip,
            int(self._t0 + (lo + s0) * ms),
            int(self._t0 + (cut[1] - 1) * ms),
        )
        wrists = [features.SLICES["right_hand"].start, features.SLICES["left_hand"].start]
        if np.isfinite(clip[s0:s1, wrists, 0]).any(axis=1).mean() < self.min_hand_share:
            return None  # the tagger saw movement, but there is no hand to read a sign from
        mirrored = {"auto": None, "right": False, "left": True}[self.hand]
        probs = self.model.classify(clip, (s0, s1), mirrored, self.prior_correction)
        if probs is None:
            return None
        best = best_variants(self.model, probs, self.top)
        return segment, [(self.model.glosses[i], p) for i, p in best], probs

    def _classify(self, cut: tuple[int, int]) -> list[tuple[str, float]] | None:
        """Name a cut of the tagger; None for a cut without hands or a repeat."""
        named = self._named(cut)
        ms = 1000.0 / self.model.fps
        times = int(self._t0 + cut[0] * ms), int(self._t0 + (cut[1] - 1) * ms)
        self._cuts.append((*times, None if named is None else named[2]))
        if named is None:
            return None
        segment, result, _ = named
        if self.confident(result):
            # The tagger often cuts one sign in two: the sign just reported, again in the
            # cut that follows without a gap, is not a second sign (spot.repeats).
            sign = sign_name(result[0][0])
            again = self._said is not None and self._said == (sign, cut[0])
            self._said = (sign, cut[1])
            if again:
                if self._row is not None:  # only the trace tells that a cut was left out
                    self._row["repeat"] = result[0][0]
                return None
        # Kept for the log with the result it belongs to: a cut that is not reported
        # (no hands, a repeat) must not take the place of the frames of the last sign.
        self.last_segment, self.last_cut = segment, cut
        return result

    def confident(self, result: list[tuple[str, float]]) -> bool:
        return bool(result) and result[0][1] >= self.min_confidence

    def take_cuts(self) -> list[tuple[int, int, np.ndarray | None]]:
        """Return every cut the tagger made since the last call (the newest 64 at most).

        Unlike :meth:`feed`, this leaves no cut out. A test recording counts them all.

        Returns:
            ``(first_ms, last_ms, probs)`` per cut. ``probs`` is the probability of every
            class of the model, or None for a cut without hands. With an "other sign"
            class, ``1 - sum(probs)`` is its probability.
        """
        cuts = list(self._cuts)
        self._cuts.clear()
        return cuts

    def trace(self, t_ms: int, points: np.ndarray, problem: str | None) -> dict[str, Any] | None:
        """For ``trace.jsonl``: the tag probabilities (begin, inside, no sign) of the
        newest tagged frame, and under ``repeat`` a sign that was not reported again
        because the cut before it was the same sign."""
        return None if self._row is None else {**self._row, "problem": problem}


def describe(result: list[tuple[str, float]], sure: bool) -> str:
    """One line on the last sign that was cut, for the status line and the terminal."""
    if not result:
        return "last sign: not classified (no hand detected in most of it)"
    line = "  ".join(f"{g} {p:.0%}" for g, p in result)
    return f"last sign: {line}" + ("" if sure else "  (too unsure to show)")


def save_stream(
    log: Path, t_ms: list[int], points: list[np.ndarray], aspect: float, path: Path | None = None
) -> Path:
    """Keep the landmarks of every frame of a session as ``stream-NNN.npz``, so that it can
    be played again without the camera (:func:`replay`). Personal data, as the signs are.
    ``path`` is the file of an earlier call for the same session, which is replaced."""
    log.mkdir(parents=True, exist_ok=True)
    if path is None:
        path = log / f"stream-{len(list(log.glob('stream-*.npz'))) + 1:03d}.npz"
    # Written beside the file and moved over it: a session that is killed while saving
    # keeps the last whole file.
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez_compressed(
            f, t_ms=np.array(t_ms, np.int64), points=np.stack(points), aspect=aspect
        )
    part.replace(path)
    return path


def replay(
    recogniser: Recogniser | Spotter | TagRecogniser,
    stream: Path,
    say: Callable[[str], None] = print,
) -> list[tuple[int, list[tuple[str, float]]]]:
    """Feed a saved session (:func:`save_stream`) to the recogniser as the camera did and
    report each sign with the time it was reported at; returns (t_ms, result) of each."""
    if not stream.is_file():
        raise InputMissingError(f"stream not found: {stream}")
    with np.load(stream) as doc:
        if not {"t_ms", "points", "aspect"} <= set(doc.files):
            raise DataFormatError(f"{stream}: not a stream saved by `finsl demo --log`")
        t_ms, points, aspect = doc["t_ms"], doc["points"], float(doc["aspect"])
    recogniser.frame_size(aspect)
    found = []
    results = [(int(t), recogniser.feed(int(t), p)) for t, p in zip(t_ms, points, strict=True)]
    while len(t_ms) and (last := recogniser.end()) is not None:
        results.append((int(t_ms[-1]), last))
    for t, result in results:
        if result is not None:
            found.append((t, result))
            say(f"{t / 1000:7.1f} s  {describe(result, recogniser.confident(result))}")
    return found


def trace_row(
    t_ms: int, points: np.ndarray, segmenter: Segmenter, problem: str | None
) -> dict[str, Any]:
    """One frame of the session for ``trace.jsonl``: what the segmenter saw and decided, to
    find out afterwards why a sign was or was not followed."""

    def xy(i: int) -> list[float] | None:
        return [round(float(v), 3) for v in points[i]] if np.isfinite(points[i]).all() else None

    return {
        "t": t_ms,
        "signing": segmenter.signing,
        "ignored": segmenter.ignored,
        "problem": problem,
        "shoulders": [xy(L_SHOULDER), xy(R_SHOULDER)],
        "wrists": [xy(w) for w in WRISTS],
        "rest": [None if r is None else [round(float(v), 3) for v in r] for r in segmenter.rest],
        "hands": [
            bool(np.isfinite(points[features.SLICES[h].start, 0]))
            for h in ("left_hand", "right_hand")
        ],
    }
