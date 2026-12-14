"""Webcam conditions on a clip of stored points: what an ordinary camera loses.

One function, :func:`degrade`, serves two uses: a test that degrades whole dictionary videos
before the tagger, and a training variation that degrades a share of the sign views. It works
on points (T, N_POINTS, 2) in any frame, given their own shoulder reference
(:func:`features.shoulder_frame`): image heights for stored clips, shoulder widths for model
views. y grows downwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import features

HANDS = ("right_hand", "left_hand")


@dataclass(frozen=True)
class Conditions:
    """One draw of the conditions; None or 0 switches a part off.

    edge: the bottom of the picture lies this many shoulder widths below the shoulder
        midpoint; a hand whose wrist is below it is missing in that frame.
    lose_other: share of the frames, one contiguous run, in which the non-dominant hand is
        missing. lose_dominant: the same for the dominant hand.
    fps: the camera delivers only this many frames per second; each is repeated to the store
        rate ``store_fps``.
    noise: Gaussian point noise, standard deviation in shoulder widths.
    """

    edge: float | None = None
    lose_other: float = 0.0
    lose_dominant: float = 0.0
    fps: float | None = None
    noise: float = 0.0


def draw(rng: np.random.Generator) -> Conditions:
    """The training ranges: edge 1.0-2.0 shoulder widths, non-dominant hand lost for 30-100%
    of the frames, dominant hand for 0-25%, 12-20 fps, noise 0.005-0.02 shoulder widths."""
    return Conditions(
        edge=float(rng.uniform(1.0, 2.0)),
        lose_other=float(rng.uniform(0.3, 1.0)),
        lose_dominant=float(rng.uniform(0.0, 0.25)),
        fps=float(rng.uniform(12.0, 20.0)),
        noise=float(rng.uniform(0.005, 0.02)),
    )


def _run(n: int, share: float, rng: np.random.Generator) -> slice:
    k = int(round(share * n))
    if k <= 0:
        return slice(0, 0)
    start = int(rng.integers(0, n - k + 1))
    return slice(start, start + k)


def degrade(
    points: np.ndarray, cond: Conditions, rng: np.random.Generator, store_fps: float = 25.0
) -> np.ndarray:
    """A copy of ``points`` as the camera of ``cond`` would have delivered them. Points
    without a shoulder reference are returned unchanged."""
    out = np.array(points, dtype=np.float32, copy=True)
    ref = features.shoulder_frame(out)
    if ref is None or len(out) == 0:
        return out
    centre, width = ref
    n = len(out)
    if cond.fps and cond.fps < store_fps:
        src = np.floor(np.floor(np.arange(n) / store_fps * cond.fps) / cond.fps * store_fps)
        out = out[np.clip(src.astype(np.int64), 0, n - 1)]
    if cond.noise > 0:
        found = np.isfinite(out)
        out[found] += rng.normal(0.0, cond.noise * width, size=int(found.sum())).astype(np.float32)
    dominant = "left_hand" if features.left_dominant(out) else "right_hand"
    other = "right_hand" if dominant == "left_hand" else "left_hand"
    for part, share in ((other, cond.lose_other), (dominant, cond.lose_dominant)):
        if share > 0:
            out[_run(n, share, rng), features.SLICES[part]] = np.nan
    if cond.edge is not None:
        line = centre[1] + cond.edge * width
        for part in HANDS:
            sl = features.SLICES[part]
            wrist_y = out[:, sl.start, 1]
            below = np.isfinite(wrist_y) & (wrist_y > line)
            out[below, sl] = np.nan
    return out
