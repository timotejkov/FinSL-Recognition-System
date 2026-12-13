"""Live demo: camera, landmarks drawn over the video, recognised sign as an overlay.

``finsl demo --model model.pt`` opens a window. One sign is the time the hands spend above
the rest line drawn across the picture: raise the hands, make the sign, lower them. The
segment then goes through the same steps as a test clip in training (aspect, resampling to
the model frame rate, token window, shoulder normalisation, mirroring; see
:func:`finsl.model.train.live_view`), and the sign is shown when the model is confident
enough. Nothing is shown otherwise.

The model was trained mostly on signs cut from conversations; a sign made from rest also
contains the movement to and from the rest position, which is the condition the citation
test of cross-validation measures.
"""

from __future__ import annotations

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


def rest_line_y(points: np.ndarray, rest_line: float) -> float | None:
    """Height of the rest line in the frame (image heights from the top): ``rest_line``
    shoulder widths below the shoulders. None when a shoulder is missing."""
    ls, rs = points[L_SHOULDER], points[R_SHOULDER]
    if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
        return None
    return float((ls[1] + rs[1]) / 2 + rest_line * np.linalg.norm(ls - rs))


def hands_raised(points: np.ndarray, rest_line: float) -> bool:
    """True when a wrist of the pose is above the rest line. The pose wrists are used and
    not the hand landmarks, which drop out for a few frames when a hand moves fast."""
    line = rest_line_y(points, rest_line)
    if line is None:
        return False
    return any(np.isfinite(points[w, 1]) and points[w, 1] < line for w in WRISTS)


@dataclass
class Segment:
    t_ms: np.ndarray  # (T,) with a little context on both sides
    points: np.ndarray  # (T, N_POINTS, 2)
    start_ms: int  # first frame with a hand raised
    end_ms: int  # last frame with a hand raised


@dataclass
class Segmenter:
    """Cuts the frame stream into signs: from a hand rising above the rest line until both
    are below it again for ``gap_ms``."""

    rest_line: float = 1.0
    gap_ms: int = 300
    min_ms: int = 200  # shorter: a twitch, dropped
    max_ms: int = 5000  # longer: not one sign (hands held up, gesturing), dropped
    context_ms: int = 200  # kept around the sign, as around corpus tokens in a store
    signing: bool = field(default=False, init=False)  # a sign is in progress
    _frames: deque[tuple[int, np.ndarray]] = field(default_factory=deque, init=False, repr=False)
    _start: int | None = field(default=None, init=False)
    _last: int = field(default=0, init=False)
    _too_long: bool = field(default=False, init=False)

    def feed(self, t_ms: int, points: np.ndarray) -> Segment | None:
        """Add a frame; returns the sign that this frame completes, if any."""
        raised = hands_raised(points, self.rest_line)
        if not self._too_long:
            self._frames.append((t_ms, points))
        if self._start is None:
            while self._frames[0][0] < t_ms - self.context_ms:
                self._frames.popleft()
            if raised:
                self._start = self._last = t_ms
        elif raised:
            self._last = t_ms
            if t_ms - self._start > self.max_ms:
                # Wait for the hands to come down, without keeping the frames.
                self._too_long = True
                self._frames.clear()
        elif t_ms - self._last >= self.gap_ms:
            return self.end()
        self.signing = self._start is not None and not self._too_long
        return None

    def end(self) -> Segment | None:
        """Close the sign in progress (hands lowered, or the input ended); None when there
        is none or it is too short or too long to be one sign."""
        start, self._start = self._start, None
        too_long, self._too_long = self._too_long, False
        self.signing = False
        if start is None or too_long or self._last - start < self.min_ms:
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
    """Segments the stream and classifies each sign; returns the top signs or nothing."""

    model: SignModel
    hand: str = "auto"
    min_confidence: float = 0.5
    prior_correction: bool = True
    # A sign needs a detected hand in at least this share of its frames.
    min_hand_share: float = 0.5
    top: int = 3
    segmenter: Segmenter = field(default_factory=Segmenter)

    def __post_init__(self) -> None:
        if self.hand not in HANDS:
            raise ConfigError(f"hand must be one of {HANDS}, not {self.hand!r}")

    def feed(self, t_ms: int, points: np.ndarray) -> list[tuple[str, float]] | None:
        """Add a frame. Returns (gloss, probability) of the best signs, best first, when
        this frame completes a sign that is recognised with enough confidence."""
        seg = self.segmenter.feed(t_ms, points)
        return None if seg is None else self.classify(seg)

    def end(self) -> list[tuple[str, float]] | None:
        """The input ended: classify the sign in progress, if any."""
        seg = self.segmenter.end()
        return None if seg is None else self.classify(seg)

    def classify(self, seg: Segment) -> list[tuple[str, float]] | None:
        fps = self.model.fps
        clip = F.resample(seg.points, seg.t_ms, fps)
        t0 = int(seg.t_ms[0])
        s0 = int((seg.start_ms - t0) * fps / 1000.0)
        s1 = min(len(clip), int((seg.end_ms - t0) * fps / 1000.0) + 1)
        wrists = [F.SLICES["right_hand"].start, F.SLICES["left_hand"].start]
        hand = np.isfinite(clip[s0:s1, wrists, 0]).any(axis=1)
        if s1 <= s0 or hand.mean() < self.min_hand_share:
            return None
        # Left-handed signers are mirrored as left-hand tokens are in training. "auto" is
        # the rule used for dictionary clips: the hand that moves more is the dominant one.
        mirrored = {"auto": None, "right": False, "left": True}[self.hand]
        probs = self.model.classify(clip, (s0, s1), mirrored, self.prior_correction)
        if probs is None:
            return None
        best = np.argsort(-probs)[: self.top]
        if probs[best[0]] < self.min_confidence:
            return None
        return [(self.model.glosses[i], float(probs[i])) for i in best]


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


def draw_result(bgr: np.ndarray, result: list[tuple[str, float]]) -> np.ndarray:
    """The best sign in large type with the runners-up below it, on a dark band."""
    from PIL import Image, ImageDraw

    h = bgr.shape[0]
    big, small = _font(h // 10), _font(h // 24)
    img = Image.fromarray(bgr[:, :, ::-1]).convert("RGBA")
    band = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(band)
    draw.rectangle((0, 0, img.width, h // 5), fill=(0, 0, 0, 150))
    gloss, p = result[0]
    draw.text((h // 30, h // 60), f"{gloss}  {p:.0%}", font=big, fill=(255, 255, 255, 255))
    rest = "   ".join(f"{g} {q:.0%}" for g, q in result[1:])
    draw.text((h // 30, h // 7), rest, font=small, fill=(200, 200, 200, 255))
    out = np.asarray(Image.alpha_composite(img, band).convert("RGB"))
    return np.ascontiguousarray(out[:, :, ::-1])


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


def _line(result: list[tuple[str, float]]) -> str:
    return "  ".join(f"{g} {p:.0%}" for g, p in result)


def run(
    backend: Any,
    recogniser: Recogniser,
    camera: int = 0,
    video: Path | None = None,
) -> None:  # pragma: no cover - needs a camera or video, a display and MediaPipe
    """Show the camera (or a video file) with landmarks and recognised signs until q or Esc."""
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
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            h, w = bgr.shape[:2]
            points = frame_points(parts, w / h)
            new = recogniser.feed(t, points)
            if new is not None:
                result, result_at = new, t
                print(_line(new), flush=True)
            elif recogniser.segmenter.signing or t - result_at > RESULT_SHOWN_MS:
                result = None
            draw_landmarks(cv2, bgr, points, w / h)
            line = rest_line_y(points, recogniser.segmenter.rest_line)
            if video is None:
                bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            if line is not None:
                colour = (80, 220, 80) if recogniser.segmenter.signing else (160, 160, 160)
                cv2.line(bgr, (0, int(line * h)), (w, int(line * h)), colour, 1)
            if result is not None:
                bgr = draw_result(bgr, result)
            cv2.imshow(WINDOW, bgr)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        else:
            last = recogniser.end()
            if last is not None:
                print(_line(last), flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
