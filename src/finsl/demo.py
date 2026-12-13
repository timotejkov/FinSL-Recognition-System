"""Live demo: camera, landmarks drawn over the video, recognised sign as an overlay.

``finsl demo --model model.pt`` opens a window. One sign is one excursion of the hands from
where they rest: make the sign and bring the hands back, or out of the picture (a green dot
shows while a sign is being followed; see :class:`Segmenter`). The segment then goes through
the same steps as a test clip in training (aspect, resampling to the model frame rate, token
window, shoulder normalisation, mirroring; see :func:`finsl.model.train.live_view`). The
sign is shown when the model is confident enough; a status line at the bottom (and the
terminal) reports every sign that was cut, also the ones too unsure to show.

The model was trained mostly on signs cut from conversations; a sign made from rest also
contains the movement to and from the rest position, which is the condition the citation
test of cross-validation measures.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BackendError, ConfigError, InputMissingError
from .model import features as F
from .model.train import SignModel

HANDS = ("auto", "right", "left")
POSE = F.SLICES["pose"].start
L_SHOULDER, R_SHOULDER = POSE + F.L_SHOULDER, POSE + F.R_SHOULDER
WRISTS = (POSE + F.L_WRIST, POSE + F.R_WRIST)


def frame_points(parts: dict[str, np.ndarray], aspect: float) -> np.ndarray:
    """One frame of backend output as stored features: (N_POINTS, 2), x in image heights."""
    raw = F.RawFrames(
        t_ms=np.zeros(1, np.int64),
        pose=parts["pose"][None],
        face=parts["face"][None],
        left_hand=parts["left_hand"][None],
        right_hand=parts["right_hand"][None],
    )
    pts = F.select_points(raw)[0]
    pts[:, 0] *= np.float32(aspect)
    return pts


def framing_problem(points: np.ndarray) -> str | None:
    """What is wrong with where the signer is in the picture, as an instruction to them;
    None when the head, the shoulders and the space in front of the chest are all in it.
    A wrist that leaves the picture ends the sign it was making, so this comes first."""
    ls, rs = points[L_SHOULDER], points[R_SHOULDER]
    if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
        return "nobody in the picture: your shoulders must be visible"
    nose = points[POSE]
    if not np.isfinite(nose).all() or nose[1] < 0:
        return "your head is out of the picture: move back"
    # Signs reach down to about 1.2 shoulder widths below the shoulders.
    if (ls[1] + rs[1]) / 2 + 1.2 * np.linalg.norm(ls - rs) > 1:
        return "too close: move back until the picture shows you down to the waist"
    return None


@dataclass
class Segment:
    t_ms: np.ndarray  # (T,) with a little context on both sides
    points: np.ndarray  # (T, N_POINTS, 2)
    start_ms: int  # first frame with a hand away from rest or moving
    end_ms: int  # last such frame


@dataclass
class Segmenter:
    """Cuts the frame stream into signs. A sign is an excursion of a hand from where it
    rests: it starts when a wrist leaves its rest position, moves fast or comes into the
    picture, and ends when both wrists have been back at rest (or out of the picture) for
    ``gap_ms``. A hold in the middle of a sign is away from rest, so it does not end it;
    hands that stay still somewhere else for ``still_ms`` have a new rest position there,
    and what led to it is dropped.

    The pose wrists are used and not the hand landmarks, which drop out for a few frames
    when a hand moves fast. Distances are in shoulder widths.
    """

    aspect: float = 16 / 9  # width / height of the picture, to tell when a wrist is in it
    radius: float = 0.25  # further than this from its rest position, a wrist is away
    min_speed: float = 0.75  # shoulder widths per second; faster than this is signing
    gap_ms: int = 300
    min_ms: int = 500  # shorter: a twitch or a piece of a movement, dropped
    max_ms: int = 5000  # longer: not one sign (gesturing), dropped
    still_ms: int = 2000  # hands still for this long away from rest: no sign, a new rest
    context_ms: int = 200  # kept around the sign, as around corpus tokens in a store
    rest_follow_ms: float = 1000.0  # how fast the rest position follows a resting wrist
    signing: bool = field(default=False, init=False)  # a sign is in progress
    # Why the last movement was not a sign; cleared when the next one starts.
    ignored: str = field(default="", init=False)
    _frames: deque[tuple[int, np.ndarray]] = field(default_factory=deque, init=False, repr=False)
    _recent: deque[tuple[int, np.ndarray]] = field(default_factory=deque, init=False, repr=False)
    _rest: list[np.ndarray | None] | None = field(default=None, init=False)
    _start: int | None = field(default=None, init=False)
    _last: int = field(default=0, init=False)
    _dropped: bool = field(default=False, init=False)
    _prev_t: int = field(default=0, init=False)
    _moved: int = field(default=0, init=False)  # last frame with a wrist moving fast

    def _active(self, t_ms: int, points: np.ndarray) -> bool:
        """True when a wrist is away from its rest position or moving fast. While no sign
        is in progress, the rest positions follow the wrists."""
        ls, rs = points[L_SHOULDER], points[R_SHOULDER]
        if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
            return False
        width = float(np.linalg.norm(ls - rs))
        wrists = points[list(WRISTS)].copy()
        x, y = wrists[:, 0], wrists[:, 1]
        seen = np.isfinite(x) & (x >= 0) & (x <= self.aspect) & (y >= 0) & (y <= 1)
        wrists[~seen] = np.nan
        # Speed over the last 100 ms or so; over one frame it is mostly landmark noise.
        while len(self._recent) > 1 and self._recent[1][0] <= t_ms - 100:
            self._recent.popleft()
        self._recent.append((t_ms, wrists))
        t_old, old = self._recent[0]
        speed = np.linalg.norm(wrists - old, axis=1) / width / max(t_ms - t_old, 1) * 1000
        if self._rest is None:  # the first frame: wherever the hands are is rest
            self._rest = [w if ok else None for w, ok in zip(wrists, seen, strict=True)]
        active = False
        for i, (w, ok) in enumerate(zip(wrists, seen, strict=True)):
            rest = self._rest[i]
            moving = ok and speed[i] > self.min_speed
            if moving:
                self._moved = t_ms
            if self._dropped:
                # What is going on is no sign: it ends when the hands stop, wherever that
                # is, and there they rest.
                self._rest[i] = w if ok else None
                active = active or moving
                continue
            away = ok and (rest is None or np.linalg.norm(w - rest) > self.radius * width)
            if away or moving:
                active = True
            elif self._start is None:
                follow = min(1.0, (t_ms - self._prev_t) / self.rest_follow_ms)
                self._rest[i] = None if not ok else rest + (w - rest) * follow
        self._prev_t = t_ms
        return active

    @property
    def rest(self) -> list[np.ndarray | None]:
        """Rest positions of the left and right wrist; None for one out of the picture."""
        return list(self._rest) if self._rest is not None else [None, None]

    def feed(self, t_ms: int, points: np.ndarray) -> Segment | None:
        """Add a frame; returns the sign that this frame completes, if any."""
        active = self._active(t_ms, points)
        if not self._dropped:
            self._frames.append((t_ms, points))
        if self._start is None:
            while self._frames[0][0] < t_ms - self.context_ms:
                self._frames.popleft()
            if active:
                self._start = self._last = self._moved = t_ms
                self.ignored = ""
        elif active:
            self._last = t_ms
            settled = t_ms - self._moved >= self.still_ms
            if (settled or t_ms - self._start > self.max_ms) and not self._dropped:
                # Not one sign. Hands that stopped somewhere else rest there from now on.
                self._dropped = True
                self._frames.clear()
                self.ignored = (
                    f"hands were still for {self.still_ms / 1000:g} s: that is their rest "
                    "position now"
                    if settled
                    else f"movement longer than {self.max_ms / 1000:g} s"
                )
        elif t_ms - self._last >= self.gap_ms:
            return self.end()
        self.signing = self._start is not None and not self._dropped
        return None

    def end(self) -> Segment | None:
        """Close the sign in progress (hands lowered, or the input ended); None when there
        is none or it is too short or too long to be one sign."""
        start, self._start = self._start, None
        too_long, self._dropped = self._dropped, False
        self.signing = False
        if start is None or too_long:
            return None
        if self._last - start < self.min_ms:
            self.ignored = f"movement shorter than {self.min_ms / 1000:g} s"
            return None
        keep = [(t, p) for t, p in self._frames if t <= self._last + self.context_ms]
        return Segment(
            t_ms=np.array([t for t, _ in keep], np.int64),
            points=np.stack([p for _, p in keep]),
            start_ms=start,
            end_ms=self._last,
        )


@dataclass
class Recogniser:
    """Segments the stream and classifies each sign."""

    model: SignModel
    hand: str = "auto"
    min_confidence: float = 0.5
    prior_correction: bool = True
    # A sign needs a detected hand in at least this share of its frames.
    min_hand_share: float = 0.5
    top: int = 3
    segmenter: Segmenter = field(default_factory=Segmenter)
    last_segment: Segment | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.hand not in HANDS:
            raise ConfigError(f"hand must be one of {HANDS}, not {self.hand!r}")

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
        clip = F.resample(seg.points, seg.t_ms, fps)
        t0 = int(seg.t_ms[0])
        s0 = int((seg.start_ms - t0) * fps / 1000.0)
        s1 = min(len(clip), int((seg.end_ms - t0) * fps / 1000.0) + 1)
        wrists = [F.SLICES["right_hand"].start, F.SLICES["left_hand"].start]
        hand = np.isfinite(clip[s0:s1, wrists, 0]).any(axis=1)
        if s1 <= s0 or hand.mean() < self.min_hand_share:
            return []
        # Left-handed signers are mirrored as left-hand tokens are in training. "auto" is
        # the rule used for dictionary clips: the hand that moves more is the dominant one.
        mirrored = {"auto": None, "right": False, "left": True}[self.hand]
        probs = self.model.classify(clip, (s0, s1), mirrored, self.prior_correction)
        if probs is None:
            return []
        best = np.argsort(-probs)[: self.top]
        return [(self.model.glosses[i], float(probs[i])) for i in best]

    def confident(self, result: list[tuple[str, float]]) -> bool:
        """Whether a result is sure enough to show."""
        return bool(result) and result[0][1] >= self.min_confidence


# ----------------------------------------------------------------------- guided test


@dataclass
class Guide:
    """A test programme: signs to make in order, each with a reference video, and what the
    recogniser answered for each."""

    items: list[tuple[str, Path]]  # (gloss, reference video)
    attempts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def current(self) -> tuple[str, Path] | None:
        """The sign to make now; None when the programme is finished."""
        n = len(self.attempts)
        return self.items[n] if n < len(self.items) else None

    def record(self, result: list[tuple[str, float]]) -> dict[str, Any]:
        """Score a classified sign against the current item and move to the next."""
        if self.current is None:
            raise ValueError("the programme is finished")
        expected = self.current[0]
        glosses = [g for g, _ in result]
        attempt = {
            "n": len(self.attempts) + 1,
            "expected": expected,
            "result": result,
            "top1": glosses[:1] == [expected],
            "top3": expected in glosses[:3],
        }
        self.attempts.append(attempt)
        return attempt

    def undo(self) -> None:
        """Take back the last attempt (a stray movement was scored), to make it again."""
        if self.attempts:
            self.attempts.pop()

    def summary(self) -> str:
        n = len(self.attempts)
        top1 = sum(a["top1"] for a in self.attempts)
        top3 = sum(a["top3"] for a in self.attempts)
        return f"{top1} of {n} right, {top3} of {n} in the top 3"


def guide_items(
    model: SignModel, glosses: list[str], videos: Path, rounds: int = 1
) -> list[tuple[str, Path]]:
    """The programme for ``glosses`` (as the model names them, or without a bracketed
    variant where that is unambiguous), ``rounds`` times over. The reference video of a
    sign is the first file under ``videos`` named like Signbank's, ``<gloss>-<id>_vid*``."""
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items = []
    for name in glosses:
        match = [g for g in model.glosses if g == name] or [
            g for g in model.glosses if g.split("(")[0] == name
        ]
        if len(match) != 1:
            raise ConfigError(
                f"{name!r} is {'ambiguous' if match else 'not a sign of this model'}; "
                f"its signs: {', '.join(model.glosses)}"
            )
        sign_id = model.signs[model.glosses.index(match[0])].rsplit(":", 1)[-1]
        found = sorted(videos.rglob(f"*-{sign_id}_vid*.mp4"))
        if not found:
            raise InputMissingError(f"no reference video for {match[0]} ({sign_id}) in {videos}")
        items.append((match[0], found[0]))
    return items * rounds


# ------------------------------------------------------------------------------ window

HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10)]
HAND_BONES += [(10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18)]
HAND_BONES += [(18, 19), (19, 20), (0, 17)]
ARM_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# BGR. The signer's right hand, left hand, body and lips.
COLOURS = {
    "right_hand": (80, 160, 255),
    "left_hand": (255, 200, 60),
    "pose": (220, 220, 220),
    "lips": (160, 160, 255),
}
RESULT_SHOWN_MS = 3000
WINDOW = "FinSL demo (q: quit)"


def draw_landmarks(cv2: Any, bgr: np.ndarray, points: np.ndarray, aspect: float) -> None:
    """Draw the points the model sees on the frame, in place."""
    h = bgr.shape[0]
    px = points / np.array([aspect, 1.0], np.float32) * np.array([bgr.shape[1], h], np.float32)
    ok = np.isfinite(px).all(axis=1)

    def bones(part: str, pairs: list[tuple[int, int]]) -> None:
        o = F.SLICES[part].start
        for a, b in pairs:
            if ok[o + a] and ok[o + b]:
                pa, pb = px[o + a].astype(int), px[o + b].astype(int)
                cv2.line(bgr, tuple(pa), tuple(pb), COLOURS[part], 2, cv2.LINE_AA)

    bones("pose", ARM_BONES)
    bones("right_hand", HAND_BONES)
    bones("left_hand", HAND_BONES)
    for part, sl in F.SLICES.items():
        r = 2 if part == "lips" else 4
        for p in px[sl][ok[sl]].astype(int):
            cv2.circle(bgr, tuple(p), r, COLOURS[part], -1, cv2.LINE_AA)


@lru_cache
def _font(size: int) -> Any:
    from PIL import ImageFont

    # Glosses have Ä and Ö, which OpenCV's own text drawing lacks.
    for name in ("Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def draw_text(
    bgr: np.ndarray,
    result: list[tuple[str, float]] | None,
    status: str = "",
    warn: bool = False,
) -> np.ndarray:
    """The recognised sign in large type with the runners-up below it, on a dark band at
    the top, and a small status line at the bottom (amber with ``warn``). Drawn with Pillow
    for Ä and Ö."""
    from PIL import Image, ImageDraw

    h = bgr.shape[0]
    big, small = _font(h // 10), _font(h // 24)
    img = Image.fromarray(bgr[:, :, ::-1]).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if result:
        draw.rectangle((0, 0, img.width, h // 5), fill=(0, 0, 0, 150))
        gloss, p = result[0]
        draw.text((h // 30, h // 60), f"{gloss}  {p:.0%}", font=big, fill=(255, 255, 255, 255))
        rest = "   ".join(f"{g} {q:.0%}" for g, q in result[1:])
        draw.text((h // 30, h // 7), rest, font=small, fill=(200, 200, 200, 255))
    if status:
        draw.rectangle((0, h - h // 16, img.width, h), fill=(0, 0, 0, 150))
        colour = (255, 190, 60, 255) if warn else (200, 200, 200, 255)
        draw.text((h // 30, h - h // 18), status, font=small, fill=colour)
    out = np.asarray(Image.alpha_composite(img, layer).convert("RGB"))
    return np.ascontiguousarray(out[:, :, ::-1])


def guide_panel(
    cv2: Any, height: int, reference: np.ndarray | None, lines: list[tuple[str, int]]
) -> np.ndarray:
    """The right half of the guided view: text lines (text, font size) above the frame of
    the reference video, on black."""
    from PIL import Image, ImageDraw

    width = height * 8 // 9
    panel = np.zeros((height, width, 3), np.uint8)
    if reference is not None:
        rh = min(height // 2, reference.shape[0] * width // reference.shape[1])
        panel[height - rh :] = cv2.resize(reference, (width, rh))
    img = Image.fromarray(panel[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    y = height // 30
    for text, size in lines:
        draw.text((height // 30, y), text, font=_font(size), fill=(255, 255, 255))
        y += size * 3 // 2
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def describe(result: list[tuple[str, float]], sure: bool) -> str:
    """One line on the last sign that was cut, for the status line and the terminal."""
    if not result:
        return "last sign: not classified (no hand detected in most of it)"
    line = "  ".join(f"{g} {p:.0%}" for g, p in result)
    return f"last sign: {line}" + ("" if sure else "  (too unsure to show)")


def _frames(cv2: Any, cap: Any, live: bool) -> Iterator[tuple[int, np.ndarray]]:
    """(t_ms, BGR frame) with increasing timestamps: the clock for a camera, the file's own
    for a video."""
    t0, last = time.perf_counter(), -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        t = (time.perf_counter() - t0) * 1000 if live else cap.get(cv2.CAP_PROP_POS_MSEC)
        last = max(int(t), last + 1)
        yield last, bgr


def save_sign(
    log: Path, n: int, seg: Segment, result: list[tuple[str, float]], aspect: float
) -> None:
    """Keep what the model was given for one sign: ``sign-NNN.npz`` with the frame points,
    their times, the span and the picture's aspect, and a line in ``signs.jsonl`` with the
    answer. Landmarks of a person are personal data: the folder stays on this machine."""
    log.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        log / f"sign-{n:03d}.npz",
        t_ms=seg.t_ms,
        points=seg.points,
        span_ms=np.array([seg.start_ms, seg.end_ms]),
        aspect=aspect,
    )
    with open(log / "signs.jsonl", "a", encoding="utf-8") as f:
        row = {"sign": n, "start_ms": seg.start_ms, "end_ms": seg.end_ms, "result": result}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
            bool(np.isfinite(points[F.SLICES[h].start, 0])) for h in ("left_hand", "right_hand")
        ],
    }


def run(
    backend: Any,
    recogniser: Recogniser,
    camera: int = 0,
    video: Path | None = None,
    log: Path | None = None,
    guide: Guide | None = None,
) -> None:  # pragma: no cover - needs a camera or video, a display and MediaPipe
    """Show the camera (or a video file) with landmarks and recognised signs until q or Esc.
    With ``log``, every sign that is cut is saved there (:func:`save_sign`) with a picture
    of the window at that moment. With ``guide``, the right half of the window shows which
    sign to make, with its reference video, and each classified sign is scored against it
    (``guide.jsonl`` in ``log``)."""
    import cv2

    if not hasattr(backend, "stream"):
        raise BackendError(f"the {backend.name} backend cannot process a live stream")
    if video is not None and not video.is_file():
        raise InputMissingError(f"video not found: {video}")
    cap = cv2.VideoCapture(camera if video is None else str(video))
    if not cap.isOpened():
        raise InputMissingError(
            f"camera {camera} cannot be opened (on macOS, allow the terminal to use the "
            "camera in System Settings > Privacy & Security > Camera)"
            if video is None
            else f"{video} cannot be read as a video"
        )
    if video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # The backend pulls frames one at a time, so when it yields the landmarks of a frame,
    # ``shown`` still holds that frame.
    shown: list[np.ndarray] = []

    def rgb_frames() -> Iterator[tuple[int, np.ndarray]]:
        for t, bgr in _frames(cv2, cap, live=video is None):
            shown[:] = [bgr]
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    result: list[tuple[str, float]] | None = None
    result_at = 0
    status = "make a sign, then bring your hands back to rest"
    # Numbering goes on after the signs a folder already holds from earlier runs.
    signs = len(list(log.glob("sign-*.npz"))) if log is not None else 0
    ignored = ""
    trace = None
    if log is not None:
        log.mkdir(parents=True, exist_ok=True)
        trace = open(log / "trace.jsonl", "a", encoding="utf-8")  # noqa: SIM115
    reference: Any = None  # the open reference video and the item it belongs to
    reference_of: tuple[str, Path] | None = None
    previous = ""
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            h, w = bgr.shape[:2]
            recogniser.segmenter.aspect = w / h
            points = frame_points(parts, w / h)
            new = recogniser.feed(t, points)
            if new is not None:
                # Every sign that was cut is reported; only a confident one is shown large.
                sure = recogniser.confident(new)
                status = describe(new, sure)
                print(status, flush=True)
                result, result_at = (new, t) if sure else (None, 0)
                if new and guide is not None and guide.current is not None:
                    attempt = guide.record(new)
                    verdict = "right" if attempt["top1"] else f"no: {new[0][0]} {new[0][1]:.0%}"
                    previous = f"{attempt['n']}. {attempt['expected']}: {verdict}"
                    print(previous, flush=True)
                    if log is not None:
                        log.mkdir(parents=True, exist_ok=True)
                        with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(attempt, ensure_ascii=False) + "\n")
                    if guide.current is None:
                        print(guide.summary(), flush=True)
            elif recogniser.segmenter.signing or t - result_at > RESULT_SHOWN_MS:
                result = None
            if recogniser.segmenter.ignored and recogniser.segmenter.ignored != ignored:
                status = f"ignored: {recogniser.segmenter.ignored}"
                print(status, flush=True)
            ignored = recogniser.segmenter.ignored
            problem = framing_problem(points)
            if trace is not None:
                trace.write(json.dumps(trace_row(t, points, recogniser.segmenter, problem)) + "\n")
            draw_landmarks(cv2, bgr, points, w / h)
            if video is None:
                bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            if recogniser.segmenter.signing:  # green dot: these frames belong to a sign
                cv2.circle(bgr, (w - 40, h - 80), 16, (80, 220, 80), -1, cv2.LINE_AA)
            # What the demo is doing now, before what it made of the last sign.
            now = problem or ("following your sign" if recogniser.segmenter.signing else "ready")
            bgr = draw_text(bgr, result, f"{now}   |   {status}", warn=problem is not None)
            if new is not None and log is not None and recogniser.last_segment is not None:
                signs += 1
                save_sign(log, signs, recogniser.last_segment, new, w / h)
                cv2.imwrite(str(log / f"sign-{signs:03d}.jpg"), bgr)
            if guide is not None:
                item = guide.current
                if item != reference_of:
                    if reference is not None:
                        reference.release()
                    reference = cv2.VideoCapture(str(item[1])) if item is not None else None
                    reference_of = item
                frame = None
                if reference is not None:
                    ok, frame = reference.read()
                    if not ok:  # the end: play it again
                        reference.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = reference.read()
                    frame = frame if ok else None
                n, total = len(guide.attempts), len(guide.items)
                lines = (
                    [(f"sign {n + 1} of {total}", h // 24), (item[0], h // 9)]
                    if item is not None
                    else [("finished", h // 24), (guide.summary(), h // 18)]
                )
                hint = ("u: take back the last answer", h // 36)
                panel = guide_panel(cv2, h, frame, [*lines, (previous, h // 24), hint])
                bgr = np.hstack([bgr, panel])
            cv2.imshow(WINDOW, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("u") and guide is not None and guide.attempts:
                guide.undo()
                previous = "taken back: make this sign again"
                if log is not None:
                    with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"undo": len(guide.attempts) + 1}) + "\n")
        else:
            last = recogniser.end()
            if last is not None:
                print(describe(last, recogniser.confident(last)), flush=True)
    finally:
        cap.release()
        if reference is not None:
            reference.release()
        if trace is not None:
            trace.close()
        cv2.destroyAllWindows()
