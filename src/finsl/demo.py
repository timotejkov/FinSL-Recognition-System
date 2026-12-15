"""Live demo: camera, landmarks drawn over the video, recognised sign as an overlay.

``finsl demo --model model.pt`` opens a window. A model trained with a "no sign" class
finds the signs itself (:class:`Spotter`): it is slid over the last two seconds of the
stream several times a second, and nothing has to mark where a sign starts or ends.

With a tagger (``--tagger``), a second model marks where the signs are and the classifier
names each one (:class:`TagRecogniser`).

A model without that class and without a tagger needs the signs cut by where the hands
rest (:class:`Recogniser`), which only
works when the hands rest outside the signing space between signs: one sign is one
excursion of the hands from where they rest (see :class:`Segmenter`).

Either way a green dot shows while a sign is being followed, and the stretch of a sign goes
through the same steps as a test clip in training (aspect, resampling to the model frame
rate, token window, shoulder normalisation, mirroring; see
:func:`finsl.model.train.live_view`). The sign is shown when the model is confident enough;
a status line at the bottom (and the terminal) reports what the demo is doing and every
sign it found, also the ones too unsure to show.

The model was trained mostly on signs cut from conversations; a sign made from rest also
contains the movement to and from the rest position, which is the condition the citation
test of cross-validation measures.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np

from .data.glosses import sign_name
from .errors import BackendError, ConfigError, DataFormatError, InputMissingError
from .model import features
from .model.letters import LetterModel
from .model.segment import L_SHOULDER, POSE, R_SHOULDER, WRISTS, Segment, Segmenter
from .model.spot import Decoder, Detection, by_sign, sign_numbers, window_scores
from .model.tagger import Cutter, Tagger, TagStream
from .model.train import SignModel
from .testset import (
    CONSENT,
    CONSENT_FI,
    CONSENT_KEYS,
    CONSENT_KEYS_FI,
    NOT_CUT,
    RETAKE,
    UNKNOWN,
    Recording,
    best_signs,
)

HANDS = ("auto", "right", "left")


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
    """What is wrong with where the signer is in the picture, as an instruction to them;
    None when the head, the shoulders and the space in front of the chest are all in it.
    Only a warning: nothing waits for it to be put right. However signs are found, hands
    that sign below the edge of the picture cannot be read."""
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


# With the hands at rest a wrist counts as in the picture down to this height of it.
REST_INSIDE = 0.95
FRAMING_HELD_MS = 2000


def rest_problem(points: np.ndarray, aspect: float) -> str | None:
    """:func:`framing_problem` for a signer whose hands are at rest, who is also told when
    a resting hand is out of the picture: no sign is made lower than where the hands rest,
    so a picture that holds them holds every sign."""
    problem = framing_problem(points)
    if problem is not None:
        return problem
    wrists = points[list(WRISTS)]
    if not np.isfinite(wrists).all():
        return "a resting hand is not found: rest both hands where the camera sees them"
    if (wrists[:, 1] > REST_INSIDE).any():
        return "your resting hands are below the picture: move back or tilt the camera down"
    if (wrists[:, 0] < 0).any() or (wrists[:, 0] > aspect).any():
        return "a resting hand is beside the picture: move to the middle or move back"
    return None


@dataclass
class FramingCheck:
    """The first step of a test recording at a camera: the signer rests their hands, and
    the recording can start once head, shoulders and both resting hands have been in the
    picture for ``FRAMING_HELD_MS`` without a break. Once passed it stays passed (the
    signer moves to press the key). ``measured`` goes into the session's header."""

    problem: str | None = "nobody in the picture: your shoulders must be visible"
    passed: bool = False
    measured: dict[str, Any] | None = None
    _since: int | None = None
    _rows: list[np.ndarray] = field(default_factory=list)

    def feed(self, t_ms: int, points: np.ndarray, aspect: float) -> None:
        if self.passed:
            return
        self.problem = rest_problem(points, aspect)
        if self.problem is not None:
            self._since, self._rows = None, []
            return
        if self._since is None:
            self._since = t_ms
        self._rows.append(points[[L_SHOULDER, R_SHOULDER, *WRISTS]])
        if t_ms - self._since >= FRAMING_HELD_MS:
            ls, rs, lw, rw = np.median(np.stack(self._rows), axis=0)
            self.passed = True
            self.measured = {
                "passed": True,
                "shoulder_width": round(float(np.linalg.norm(ls - rs)), 3),
                "shoulders_y": round(float((ls[1] + rs[1]) / 2), 3),
                "wrists_y": [round(float(lw[1]), 3), round(float(rw[1]), 3)],
            }

    def override(self) -> None:
        """The operator starts the recording although the check has not passed; the
        header says so, with what was wrong."""
        if not self.passed:
            self.passed = True
            self.measured = {"passed": False, "problem": self.problem}

    def lines(self) -> list[tuple[str, int]]:
        """What the signer is told, as (text, font size)."""
        if self.passed:
            state = "kuva kunnossa, välilyönti: aloita / framing is fine, space: start"
        elif self.problem is not None:
            state = self.problem
        else:
            state = "hyvä, pysy hetki paikallasi / good, stay like this for a moment"
        return [
            ("Kuvan tarkistus / Framing check", 30),
            ("Anna käsien levätä (sylissä tai sivuilla).", 22),
            ("Let your hands rest (in your lap or hanging).", 22),
            (state, 26),
        ]


def best_variants(
    model: SignModel | LetterModel, probs: np.ndarray, n: int
) -> list[tuple[int, float]]:
    """The ``n`` likeliest signs for a cut, from the probability of every class of the
    model: for each the class of its likeliest variant and the probability of all its
    variants together (:func:`finsl.model.spot.by_sign`)."""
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
        # The sign counts, whichever of its variants the model took it for.
        signs = [sign_name(g) for g, _ in result]
        attempt = {
            "n": len(self.attempts) + 1,
            "expected": expected,
            "result": result,
            "top1": signs[:1] == [sign_name(expected)],
            "top3": sign_name(expected) in signs[:3],
        }
        self.attempts.append(attempt)
        return attempt

    def skip(self) -> dict[str, Any]:
        """The current sign was made and not recognised: a miss, and on to the next."""
        return self.record([])

    def unknown(self) -> dict[str, Any]:
        """The signer does not know the current sign: no test of the recogniser, and on to
        the next."""
        attempt = self.record([])
        attempt["unknown"] = True
        return attempt

    def undo(self) -> None:
        """Take back the last attempt (a stray movement was scored), to make it again."""
        if self.attempts:
            self.attempts.pop()

    def summary(self) -> str:
        made = [a for a in self.attempts if not a.get("unknown")]
        n = len(made)
        top1 = sum(a["top1"] for a in made)
        top3 = sum(a["top3"] for a in made)
        return f"{top1} of {n} right, {top3} of {n} in the top 3"


def guide_items(
    model: SignModel, glosses: list[str], videos: Path, rounds: int = 1
) -> list[tuple[str, Path]]:
    """The programme for ``glosses`` (as the model names them, or without a bracketed
    variant where that is unambiguous), ``rounds`` times over. The reference video of a
    sign is the first file under ``videos`` named like Signbank's, ``<gloss>-<id>_vid*``,
    or the one named after ``@`` (``KOIRA@vid3706``): an entry can hold videos of several
    forms, and the first is not always the usual one."""
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items = []
    for entry in glosses:
        name, _, video = entry.partition("@")
        match = [g for g in model.glosses if g == name] or [
            g for g in model.glosses if g.split("(")[0] == name
        ]
        if len(match) != 1:
            raise ConfigError(
                f"{name!r} is {'ambiguous' if match else 'not a sign of this model'}; "
                f"its signs: {', '.join(model.glosses)}"
            )
        sign_id = model.signs[model.glosses.index(match[0])].rsplit(":", 1)[-1]
        # Signbank names end in the video's number, some with a random suffix after it.
        named = [f"{video}.mp4", f"{video}_*.mp4"] if video else ["vid*.mp4"]
        found = sorted(f for end in named for f in videos.rglob(f"*-{sign_id}_{end}"))
        if not found:
            which = f"reference video {video}" if video else "reference video"
            raise InputMissingError(f"no {which} for {match[0]} ({sign_id}) in {videos}")
        items.append((match[0], found[0]))
    return items * rounds


def programme_items(
    model: SignModel, rows: list[tuple[str, str, str]], videos: Path
) -> list[tuple[str, Path]]:
    """The programme for the (sign id, gloss, video file name) rows of a programme file
    (:func:`finsl.testset.read_programme`): every sign must be one of the model's and its
    video a file under ``videos``. The sign id decides; the gloss shown is the model's,
    whatever the file calls the sign (a gloss can be written in more than one way)."""
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items = []
    for sign, gloss, video in rows:
        if sign not in model.signs:
            raise ConfigError(f"{sign} ({gloss}) is not a sign of this model")
        found = sorted(videos.rglob(video))
        if not found:
            raise InputMissingError(f"reference video {video} of {gloss} is not in {videos}")
        items.append((model.glosses[model.signs.index(sign)], found[0]))
    return items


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
# A guided answer is complete when no sign has been followed for this long: the parts a
# tagger cuts one sign into come without a pause.
ANSWER_PAUSE_MS = 600
# The stream of a logged session is saved this often, not only at the end: a session
# that ends by closing the terminal leaves no chance to save then.
STREAM_SAVED_MS = 30_000
# How long the last page of a test recording is shown before the window closes.
RECORD_CLOSES_MS = 8000
WINDOW = "FinSL demo (q: quit)"


def draw_landmarks(cv2: Any, bgr: np.ndarray, points: np.ndarray, aspect: float) -> None:
    """Draw the points the model sees on the frame, in place."""
    h = bgr.shape[0]
    px = points / np.array([aspect, 1.0], np.float32) * np.array([bgr.shape[1], h], np.float32)
    ok = np.isfinite(px).all(axis=1)

    def bones(part: str, pairs: list[tuple[int, int]]) -> None:
        o = features.SLICES[part].start
        for a, b in pairs:
            if ok[o + a] and ok[o + b]:
                pa, pb = px[o + a].astype(int), px[o + b].astype(int)
                cv2.line(bgr, tuple(pa), tuple(pb), COLOURS[part], 2, cv2.LINE_AA)

    bones("pose", ARM_BONES)
    bones("right_hand", HAND_BONES)
    bones("left_hand", HAND_BONES)
    for part, sl in features.SLICES.items():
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
        # A line too long for the picture is set smaller, not cut off at the edge.
        room = img.width - 2 * (h // 30)
        fits = (
            small
            if small.getlength(status) <= room
            else _font(int(h // 24 * room / small.getlength(status)))
        )
        draw.text((h // 30, h - h // 18), status, font=fits, fill=colour)
    out = np.asarray(Image.alpha_composite(img, layer).convert("RGB"))
    return np.ascontiguousarray(out[:, :, ::-1])


def guide_text(height: int, width: int, lines: list[tuple[str, int]]) -> np.ndarray:
    """Text lines (text, font size) on black, each set smaller where it would not fit the
    width: sign names differ much in length and must not be cut off."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    margin = max(4, height // 30 if height < width else width // 20)
    y = margin
    for text, size in lines:
        font = _font(size)
        if text and font.getlength(text) > width - 2 * margin:
            size = max(8, int(size * (width - 2 * margin) / font.getlength(text)))
            font = _font(size)
        draw.text((margin, y), text, font=font, fill=(255, 255, 255))
        y += size * 3 // 2
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def boxed(cv2: Any, frame: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """``frame`` as large as fits in a black picture of this size, in its middle."""
    out = np.zeros((height, width, 3), np.uint8)
    if frame is None:
        return out
    scale = min(width / frame.shape[1], height / frame.shape[0])
    w, h = max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))
    y, x = (height - h) // 2, (width - w) // 2
    out[y : y + h, x : x + w] = cv2.resize(frame, (w, h))
    return out


def guide_lines(
    heading: tuple[str, str], previous: str, recording: bool, unit: int, closing: bool = False
) -> list[tuple[str, int]]:
    """The text of the guided view as (text, font size) for a unit of size: where the
    programme is and the sign to make (or how it ended), the last answer, the keys.
    ``closing`` is the last page of a test recording, which closes by itself."""
    small, large = heading
    keys = ["u: take back the last answer", "n: not recognised, next sign"]
    if closing:
        return [(small, unit // 14), ("ikkuna sulkeutuu / the window closes", unit // 24)]
    if recording:  # a test signer reads Finnish first
        keys = [
            "n: viittoin, mutta mitään ei tunnistettu",
            "    signed, nothing was recognised",
            "k: en tunne tätä viittomaa",
            "    I do not know this sign",
            "u: uudestaan / again",
        ]
    return [
        (small, unit // 24),
        (large, unit // 6 if small.startswith("sign") else unit // 14),
        (previous, unit // 24),
        *((key, unit // 30) for key in keys),
    ]


def guide_panel(
    cv2: Any, height: int, reference: np.ndarray | None, lines: list[tuple[str, int]]
) -> np.ndarray:
    """The side panel of the guided view in a wide window: text lines (text, font size)
    above the frame of the reference video, on black."""
    width = round(height * PANEL_WIDTH)
    panel = guide_text(height, width, lines)
    if reference is not None:
        rh = min(height // 2, reference.shape[0] * width // reference.shape[1])
        panel[height - rh :] = cv2.resize(reference, (width, rh))
    return panel


def guided_view(
    cv2: Any,
    picture: np.ndarray,
    reference: np.ndarray | None,
    lines: Callable[[int], list[tuple[str, int]]],
    window: tuple[int, int],
) -> np.ndarray:
    """The guided view: the camera picture with what to sign. In a window of the usual
    screen proportions the reference video is below the picture at the same size and the
    text fills a column beside the two, so that a signer standing back from the screen can
    follow the video and read the sign; in a very wide window (or one of unknown size) the
    text and a smaller video are in a panel beside the picture. ``lines`` gives the text
    lines for a unit of font size."""
    h, w = picture.shape[:2]
    if not stacked(window):
        return np.hstack([picture, guide_panel(cv2, h, reference, lines(h))])
    column = max(h // 2, round(2 * h * window[0] / window[1]) - w)
    text = guide_text(2 * h, column, lines(min(2 * h, column * 2)))
    return np.hstack([np.vstack([picture, boxed(cv2, reference, w, h)]), text])


def stacked(window: tuple[int, int]) -> bool:
    """Whether the guided view puts the reference video below the camera picture."""
    return min(window) > 0 and window[0] / window[1] < 2.2


PANEL_WIDTH = 8 / 9  # of the guided view's side panel, in picture heights


def view_height(window: tuple[int, int], aspect: float) -> int:
    """The height to draw a view of width ``aspect`` heights at, so that it is as large
    as fits in a window of (width, height): what is drawn smaller than the window is
    blown up by it and blurred, and a signer two metres from the screen cannot read it."""
    w, h = window
    if w <= 0 or h <= 0:
        return 720
    return max(240, min(1440, h, int(w / aspect)))


def fitted(image: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """``image`` in the middle of a black picture with the proportions of the window, so
    that a window that stretches its picture to fill itself does not distort it."""
    h, w = image.shape[:2]
    if min(window) <= 0:
        return image
    ratio = window[0] / window[1]
    full_w, full_h = max(w, round(h * ratio)), max(h, round(w / ratio))
    out = np.zeros((full_h, full_w, 3), np.uint8)
    y, x = (full_h - h) // 2, (full_w - w) // 2
    out[y : y + h, x : x + w] = image
    return out


def window_size(cv2: Any) -> tuple[int, int]:  # pragma: no cover - needs a display
    """The size of the demo's window, (0, 0) when it cannot be told."""
    try:
        _, _, w, h = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        return 0, 0
    return int(w), int(h)


def open_window(cv2: Any) -> None:  # pragma: no cover - needs a display
    """A window the user can enlarge or make full screen; the view follows its size."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1600, 900)


def camera_rate(cap: Any, frames: int = 15) -> dict[str, Any]:  # pragma: no cover
    """The picture size of an open camera and the frame rate it delivers now, measured
    over a few frames: cameras give fewer frames in poor light than they are set to."""
    t0, size = time.perf_counter(), [0, 0]
    for _ in range(frames):
        ok, bgr = cap.read()
        if ok:
            size = [int(bgr.shape[1]), int(bgr.shape[0])]
    return {"picture": size, "fps": round(frames / (time.perf_counter() - t0), 1)}


def consent_page(
    signer: str, texts: tuple[list[str], list[str]] = (CONSENT_FI, CONSENT)
) -> np.ndarray:
    """The page a signer reads before a recording: what is stored (``texts``, in Finnish
    and in English; a test recording's by default), and their code, which they need to
    have the recording deleted later."""
    lines = [
        (f"Koodisi / Your code: {signer}", 40),
        ("", 8),
        *((line, 22) for line in texts[0]),
        ("", 8),
        *((line, 22) for line in texts[1]),
        ("", 8),
        (CONSENT_KEYS_FI, 26),
        (CONSENT_KEYS, 26),
    ]
    return guide_text(760, 1280, lines)


def agreed(
    cv2: Any, signer: str, texts: tuple[list[str], list[str]] = (CONSENT_FI, CONSENT)
) -> bool:  # pragma: no cover - needs a display
    """Show what a recording stores and wait for the signer: True for space (agreed),
    False for q or Esc."""
    page = consent_page(signer, texts)
    while True:
        cv2.imshow(WINDOW, fitted(page, window_size(cv2)))
        key = cv2.waitKey(50) & 0xFF
        if key == ord(" "):
            return True
        if key in (ord("q"), 27):
            return False


def hand_note(model: SignModel | LetterModel, hand: str) -> str:
    """The dominant hand the demo takes the signer to have, for the status line: a wrong
    one is a common reason for wrong answers, and nothing else on the screen shows it."""
    if isinstance(model, SignModel) and model.both_views:
        return "either hand"
    return {"right": "right-handed", "left": "left-handed", "auto": "hand: auto"}[hand]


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


@dataclass
class TagRecogniser:
    """Cuts the stream with a tagger (a model that marks for every frame whether a sign
    begins, goes on or there is none; :mod:`finsl.model.tagger`) and names each cut with
    the classifier, as :func:`finsl.model.spot.spot_segments` does for a recording. A sign
    is reported about a third of a second after it ends. A sign the tagger cuts in two is
    reported once, at its first part and with that part's probability (a recording gets
    the best part's). With a letter model in place of the sign model, the cuts are named
    as letters.

    The model has a class for every variant of a sign; a result gives signs, each by the
    gloss of its likeliest variant with the probability of all its variants together
    (:func:`best_variants`). ``min_confidence`` is compared with that probability, and a
    sign cut in two is one sign also when its parts lead with different variants."""

    model: SignModel | LetterModel
    tagger: Tagger
    hand: str = "right"
    min_confidence: float = 0.5
    prior_correction: bool = True
    min_hand_share: float = 0.5
    top: int = 3
    context: int = 5  # frames kept around a cut, as around corpus tokens in a store
    single: bool = False  # signs come one at a time with a pause between (Tagger.cutting)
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
        begin, pause = self.tagger.cutting(self.single)
        self._tags, self._cutter = TagStream(self.tagger), Cutter(begin, pause=pause)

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
        """The cuts of the tagger since the last call (the newest 64 at most), each as its
        first and last ms and the probability of every sign of the model (they sum to less
        than 1 by the share of an "other sign" class), None for a cut without hands. Unlike what
        ``feed`` returns, this leaves no cut out: a test recording counts them all."""
        cuts = list(self._cuts)
        self._cuts.clear()
        return cuts

    def trace(self, t_ms: int, points: np.ndarray, problem: str | None) -> dict[str, Any] | None:
        """For ``trace.jsonl``: the tag probabilities (begin, inside, no sign) of the
        newest tagged frame, and under ``repeat`` a sign that was not reported again
        because the cut before it was the same sign."""
        return None if self._row is None else {**self._row, "problem": problem}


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


def run(
    backend: Any,
    recogniser: Recogniser | Spotter | TagRecogniser,
    camera: int = 0,
    video: Path | None = None,
    log: Path | None = None,
    guide: Guide | None = None,
    record: Recording | None = None,
) -> None:  # pragma: no cover - needs a camera or video, a display and MediaPipe
    """Show the camera (or a video file) with landmarks and recognised signs until q or Esc.
    With ``log``, every sign that is found is saved there (:func:`save_sign`) with a picture
    of the window at that moment, and the landmarks of the whole session
    (:func:`save_stream`). With ``guide``, the right half of the window shows which
    sign to make, with its reference video, and what the demo recognised until the hands
    pause is scored against it (``guide.jsonl`` in ``log``); n passes over a sign that was
    not recognised, u takes the last answer back. With ``record`` (and a guide, for signs
    made one at a time) the session is kept as a test recording (:mod:`finsl.testset`):
    landmarks, prompts and cuts, no picture; the signer agrees on the screen first."""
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
    status = recogniser.hint
    hand = hand_note(recogniser.model, recogniser.hand)
    stream_t: list[int] = []
    stream_points: list[np.ndarray] = []
    stream_path: Path | None = None
    stream_saved = 0
    aspect = 0.0
    # Confident results since the last guided answer, and the time of the newest.
    # Signs cut one at a time (--single-signs): a cut is a whole sign and its own answer.
    one = isinstance(recogniser, TagRecogniser) and recogniser.single
    said: list[list[tuple[str, float]]] = []
    said_cuts: list[tuple[int, int]] = []  # where the tagger cut them, if it did
    said_at = 0

    def answer(attempt: dict[str, Any], verdict: str) -> str:
        """A guided answer for the terminal, the log and the panel."""
        assert guide is not None
        line = f"{attempt['n']}. {attempt['expected']}: {verdict}"
        print(line, flush=True)
        if log is not None:
            log.mkdir(parents=True, exist_ok=True)
            with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(attempt, ensure_ascii=False) + "\n")
        if guide.current is None and record is None:
            print(guide.summary(), flush=True)
        return line

    # Numbering goes on after the signs a folder already holds from earlier runs.
    signs = len(list(log.glob("sign-*.npz"))) if log is not None else 0
    ignored = ""
    trace = None
    if log is not None:
        log.mkdir(parents=True, exist_ok=True)
        trace = open(log / "trace.jsonl", "a", encoding="utf-8")  # noqa: SIM115
    prompted = -1  # the place in the programme of the prompt last written to the record
    finished_at: int | None = None  # when the programme of a test recording was through
    open_window(cv2)
    if record is not None and not agreed(cv2, record.signer):
        cap.release()
        cv2.destroyAllWindows()
        return
    # At a camera a recording begins with the framing check; nothing is stored before it.
    check = FramingCheck() if record is not None and video is None else None
    if record is not None and check is None:
        stream_path = record.start(camera_rate(cap)) / "stream.npz"
    reference: Any = None  # the open reference video and the item it belongs to
    reference_of: tuple[str, Path] | None = None
    previous = ""
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            h, w = bgr.shape[:2]
            aspect = w / h
            # Drawn at the size of the window, so that text and landmarks stay sharp and
            # large when the window is.
            window = window_size(cv2)
            if guide is not None and stacked(window):
                # Two pictures above each other and at least a third of the width for text.
                tall = view_height((window[0] * 2 // 3, window[1] // 2), aspect)
            else:
                tall = view_height(window, aspect + (PANEL_WIDTH if guide is not None else 0))
            if tall != h:
                bgr = cv2.resize(bgr, (round(tall * aspect), tall))
                h, w = bgr.shape[:2]
            recogniser.frame_size(aspect)
            points = frame_points(parts, aspect)
            if check is not None:
                check.feed(t, points, aspect)
                draw_landmarks(cv2, bgr, points, aspect)
                # Read from where the signer sits: type as large as a third of the view holds.
                told = guide_text(h // 3, w, [(s, n * h // 480) for s, n in check.lines()])
                cv2.imshow(WINDOW, fitted(np.vstack([told, cv2.flip(bgr, 1)]), window))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("o") and not check.passed:
                    check.override()
                    print(f"started without a passed framing check: {check.problem}", flush=True)
                if check.passed and key in (ord(" "), ord("o")):
                    assert record is not None
                    stream_path = record.start(camera_rate(cap), check.measured) / "stream.npz"
                    check = None
                continue
            if log is not None or record is not None:
                stream_t.append(t)
                stream_points.append(points)
            new = recogniser.feed(t, points)
            if record is not None:
                # A test recording: every cut is written down, the first that began under
                # the prompt answers it, and the signer is not shown what it was taken for.
                assert guide is not None and isinstance(recogniser, TagRecogniser)
                model = recogniser.model
                for cut_ms, end_ms, probs in recogniser.take_cuts():
                    if guide.current is None:
                        break  # after the last prompt nothing is a cut of the programme
                    top = best_signs(probs, model.signs, model.glosses)
                    if record.cut(cut_ms, end_ms, top):
                        named = [(gloss, p) for _, gloss, p in top or []]
                        previous = answer(guide.record(named), "recorded")
                        if guide.current is None:
                            record.finished(t)
            elif new is not None:
                # Every sign that was cut is reported; only a confident one is shown large.
                sure = recogniser.confident(new)
                status = describe(new, sure)
                print(status, flush=True)
                result, result_at = (new, t) if sure else (None, 0)
                # In a guided test only a sign the demo commits to is an answer: with a
                # tagger, movements that are no sign are cut too and stay unsure. Signs
                # made one at a time are cut once each, so there every cut is the answer,
                # sure or not: the signer cannot try again until it is right.
                if new and (sure or one) and guide is not None and guide.current is not None:
                    said.append(new)
                    said_at = t
                    if isinstance(recogniser, TagRecogniser) and recogniser.last_cut is not None:
                        said_cuts.append(recogniser.last_cut)
            elif t - result_at > RESULT_SHOWN_MS:
                result = None
            if said and (one or (not recogniser.signing and t - said_at >= ANSWER_PAUSE_MS)):
                # One sign of the programme is one answer, also when it was cut into
                # several parts: the part the model is most certain of counts.
                assert guide is not None
                whole = None
                if isinstance(recogniser, TagRecogniser) and len(said_cuts) > 1:
                    # Guided test only: the parts between two pauses are known to be one
                    # sign here, so the stretch from the first to the last is named too.
                    whole = recogniser.name(said_cuts[0][0], said_cuts[-1][1])
                best = max([*said, *([whole] if whole else [])], key=lambda r: r[0][1])
                attempt = guide.record(best)
                attempt["parts"] = len(said)
                if whole:
                    attempt["whole"] = whole
                said, said_cuts = [], []
                verdict = "right" if attempt["top1"] else f"no: {best[0][0]} {best[0][1]:.0%}"
                previous = answer(attempt, verdict)
            kept = log if record is None else record.folder
            if kept is not None and t - stream_saved >= STREAM_SAVED_MS:
                stream_path = save_stream(kept, stream_t, stream_points, aspect, stream_path)
                stream_saved = t
            if recogniser.ignored and recogniser.ignored != ignored:
                status = f"ignored: {recogniser.ignored}"
                print(status, flush=True)
            ignored = recogniser.ignored
            problem = framing_problem(points)
            row = recogniser.trace(t, points, problem) if trace is not None else None
            if trace is not None and row is not None:
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
            draw_landmarks(cv2, bgr, points, w / h)
            if video is None:
                bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            if recogniser.signing:  # green dot: a sign is being followed
                cv2.circle(bgr, (w - 40, h - 80), 16, (80, 220, 80), -1, cv2.LINE_AA)
            # What the demo is doing now, before what it made of the last sign.
            now = problem or recogniser.doing
            bgr = draw_text(
                bgr, result, f"{now}   |   {hand}   |   {status}", warn=problem is not None
            )
            if new is not None and log is not None and recogniser.last_segment is not None:
                signs += 1
                save_sign(log, signs, recogniser.last_segment, new, w / h)
                cv2.imwrite(str(log / f"sign-{signs:03d}.jpg"), bgr)
            if guide is not None:
                item = guide.current
                if record is not None and item is not None and len(guide.attempts) != prompted:
                    prompted = len(guide.attempts)
                    sign = recogniser.model.signs[recogniser.model.glosses.index(item[0])]
                    record.prompt(prompted + 1, sign, item[0], item[1].name, t)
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
                heading = (
                    (f"sign {n + 1} of {total}", item[0])
                    if item is not None
                    else ("valmis, kiitos / finished, thank you", "")
                    if record is not None
                    else ("finished", guide.summary())
                )
                closing = record is not None and item is None
                lines = partial(guide_lines, heading, previous, record is not None, closing=closing)
                bgr = guided_view(cv2, bgr, frame, lines, window)
            cv2.imshow(WINDOW, fitted(bgr, window))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if record is not None and guide is not None:
                # A recording ends by itself when its programme is through: a window
                # left open goes on storing landmarks of whoever is in front of it. The
                # last answer can still be taken back while the last page is shown.
                if guide.current is not None:
                    finished_at = None
                elif finished_at is None:
                    finished_at = t
                elif t - finished_at >= RECORD_CLOSES_MS and key != ord("u"):
                    break
            if key == ord("n") and guide is not None and guide.current is not None:
                said, said_cuts = [], []
                if record is None:
                    previous = answer(guide.skip(), "not recognised")
                else:
                    previous = answer(guide.skip(), "recorded as not found")
                    record.key(NOT_CUT, len(guide.attempts), t)
                    if guide.current is None:
                        record.finished(t)
            if key == ord("k") and record is not None and guide is not None and guide.current:
                said, said_cuts = [], []
                previous = answer(guide.unknown(), "not known, left out")
                record.key(UNKNOWN, len(guide.attempts), t)
                if guide.current is None:
                    record.finished(t)
            if key == ord("u") and guide is not None and guide.attempts:
                if record is not None:
                    record.key(RETAKE, len(guide.attempts), t)
                    prompted = -1  # the prompt taken back appears again, as a new one
                guide.undo()
                said, said_cuts = [], []
                previous = "taken back: make this sign again"
                if log is not None:
                    with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"undo": len(guide.attempts) + 1}) + "\n")
        else:
            while (last := recogniser.end()) is not None:
                print(describe(last, recogniser.confident(last)), flush=True)
    finally:
        cap.release()
        if reference is not None:
            reference.release()
        if trace is not None:
            trace.close()
        if log is not None and stream_t:
            save_stream(log, stream_t, stream_points, aspect, stream_path)
        if record is not None and record.folder is not None:
            if stream_t:
                save_stream(record.folder, stream_t, stream_points, aspect, stream_path)
            record.end(stream_t[-1] if stream_t else 0, len(stream_t))
            print(f"recorded in {record.folder}", flush=True)
        cv2.destroyAllWindows()
