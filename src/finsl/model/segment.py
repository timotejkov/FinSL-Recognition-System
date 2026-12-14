"""Cutting a stream of frames into signs made from rest.

The live demo cuts its camera stream with :class:`Segmenter`, and a feature store cuts a
dictionary clip (a signer at rest, one sign, at rest again) with the same segmenter
(:func:`signing_span`), so that a model is trained and tested on dictionary signs as it
will see live ones. Needs only NumPy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from . import features

POSE = features.SLICES["pose"].start
L_SHOULDER, R_SHOULDER = POSE + features.L_SHOULDER, POSE + features.R_SHOULDER
WRISTS = (POSE + features.L_WRIST, POSE + features.R_WRIST)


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


def span_rule() -> dict[str, Any]:
    """The segmenter settings a dictionary span depends on (all but the picture's shape and
    the context kept around a sign, which a store does not cut by)."""
    seg = Segmenter()
    skip = ("aspect", "context_ms")
    return {f.name: getattr(seg, f.name) for f in fields(seg) if f.init and f.name not in skip}


def signing_span(points: np.ndarray, fps: float, aspect: float) -> tuple[int, int] | None:
    """Frames ``[start, end)`` of the sign in a clip that starts and ends at rest, as the
    segmenter cuts it from the clip played as a stream: the longest sign when it cuts
    several, None when it cuts none. ``points`` are stored features, ``aspect`` the
    width / height of the picture they come from."""
    seg = Segmenter(aspect=aspect)
    t_ms = [round(i * 1000 / fps) for i in range(len(points))]
    cuts = [seg.feed(t, p) for t, p in zip(t_ms, points, strict=True)]
    cuts.append(seg.end())
    best: tuple[int, int] | None = None
    for cut in cuts:
        if cut is not None and (best is None or cut.end_ms - cut.start_ms > best[1] - best[0]):
            best = (cut.start_ms, cut.end_ms)
    if best is None:
        return None
    return t_ms.index(best[0]), t_ms.index(best[1]) + 1
