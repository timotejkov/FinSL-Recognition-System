"""Training views with points lost as a camera loses them.

The dictionary and corpus videos the models learn from show both hands, the head and the
space in front of the chest. A webcam often does not: the tracker misses a hand for a few
frames at a time, the picture ends above the waist or below the forehead, and some signers
make two-handed signs with one hand. These functions remove from a training clip the points
such a picture would not have, so that a model meets them before it is used.

All of them change ``clip`` (T, N_POINTS, 2) in place. Places are given in shoulder widths
from the shoulder midpoint (``centre``, ``width``), with y pointing down as in the picture,
so the same setting means the same for a normalised view (centre 0, width 1) and for stored
points in picture coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import L_WRIST, N_HAND, POSE_POINTS, R_WRIST, SLICES

L_ELBOW, R_ELBOW = 13, 14
NOSE = 0
# Mean length of a run of frames in which the tracker loses a hand.
BURST_FRAMES = 4.0
# Runs of that length that start again after one frame lose this share, and no more.
MOST_FRAMES_LOST = BURST_FRAMES / (BURST_FRAMES + 1)
# A hand or the mouth counts as out of the picture when this share of its points is.
OUTSIDE_SHARE = 1 / 3
# Where the picture may end: under the shoulders (a camera too close or too high) and above
# them (a camera too low). Signs reach to about 1.2 shoulder widths under the shoulders and
# the mouth is about 0.45 above them.
BOTTOM_EDGE = (0.6, 1.3)
TOP_EDGE = (0.3, 0.9)
# Where the elbow and wrist of an arm that takes no part are, for the signer's left arm
# (x is mirrored for the right): in front of the body as dictionary signers rest (medians of
# the first frames of the Signbank training clips), or hanging at the side.
REST_IN_FRONT = ((0.78, 0.85), (0.25, 0.95))
REST_AT_SIDE = ((0.62, 1.25), (0.66, 2.2))
REST_SPREAD = 0.1


@dataclass(frozen=True)
class Occlusion:
    """How often training views lose points. All zero: nothing is changed."""

    # A hand is lost in runs of frames; each view draws its share of lost frames up to this.
    # At most 0.8: runs of BURST_FRAMES with a gap of one frame cannot lose more.
    hand_miss: float = 0.0
    # Share of views in which the weaker hand is missing throughout. In half of them its
    # arm also takes no part: the elbow and wrist are put at rest.
    one_hand: float = 0.0
    # Share of views seen through a picture that ends early, at the bottom or at the top.
    edge_cut: float = 0.0

    def __post_init__(self) -> None:
        for name in ("hand_miss", "one_hand", "edge_cut"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 0 and under 1")
        if self.hand_miss > MOST_FRAMES_LOST:
            raise ValueError(f"hand_miss must be at most {MOST_FRAMES_LOST}")

    def __bool__(self) -> bool:
        return bool(self.hand_miss or self.one_hand or self.edge_cut)


def _pose(point: int) -> int:
    return SLICES["pose"].start + POSE_POINTS.index(point)


def lose_hands_in_runs(clip: np.ndarray, share: float, rng: np.random.Generator) -> None:
    """Each hand is lost in about ``share`` of the frames, in runs of :data:`BURST_FRAMES`."""
    if not share > 0:
        return
    end = 1 / BURST_FRAMES
    start = share * end / (1 - share)
    for part in ("right_hand", "left_hand"):
        lost = rng.random() < share
        for t in range(len(clip)):
            if lost:
                clip[t, SLICES[part]] = np.nan
            lost = rng.random() >= end if lost else rng.random() < start


def picture_edge(clip: np.ndarray, centre: np.ndarray, width: float, edge: str, at: float) -> None:
    """The picture ends ``at`` shoulder widths under (``edge`` "bottom") or above ("top") the
    shoulders. A hand, and the mouth, are lost in the frames in which a third of their points
    lie beyond; the mouth also when the nose does, since a face cut there is not found. Pose
    points stay: MediaPipe gives guessed places for body points outside the picture."""
    if edge == "bottom":
        beyond = clip[..., 1] > centre[1] + at * width
    elif edge == "top":
        beyond = clip[..., 1] < centre[1] - at * width
    else:
        raise ValueError(f"unknown picture edge: {edge}")
    for part in ("right_hand", "left_hand"):
        sl = SLICES[part]
        clip[beyond[:, sl].sum(axis=1) >= OUTSIDE_SHARE * N_HAND, sl] = np.nan
    lips = SLICES["lips"]
    n_lips = lips.stop - lips.start
    gone = (beyond[:, lips].sum(axis=1) >= OUTSIDE_SHARE * n_lips) | beyond[:, _pose(NOSE)]
    clip[gone, lips] = np.nan


def one_handed(
    clip: np.ndarray,
    weak: str,
    rest: tuple[tuple[float, float], tuple[float, float]] | None,
    centre: np.ndarray,
    width: float,
    rng: np.random.Generator,
) -> None:
    """The ``weak`` hand ("left" or "right") is missing in every frame. With ``rest`` (elbow
    and wrist places for a left arm) its arm takes no part either and stays there."""
    clip[:, SLICES[f"{weak}_hand"]] = np.nan
    if rest is None:
        return
    side = 1.0 if weak == "left" else -1.0
    joints = (L_ELBOW, L_WRIST) if weak == "left" else (R_ELBOW, R_WRIST)
    for joint, (x, y) in zip(joints, rest, strict=True):
        place = np.array([side * x, y]) + rng.normal(0.0, REST_SPREAD, 2)
        clip[:, _pose(joint)] = (centre + place * width).astype(clip.dtype)


def occlude(
    clip: np.ndarray,
    how: Occlusion,
    rng: np.random.Generator,
    weak: str,
    centre: np.ndarray | None = None,
    width: float = 1.0,
) -> None:
    """Remove from ``clip`` what one randomly drawn picture would not show. ``weak`` is the
    hand a one-handed signer would leave out. Without ``centre`` the clip is a normalised
    view."""
    if not how:
        return
    if centre is None:
        centre = np.zeros(2, np.float32)
    if how.one_hand and rng.random() < how.one_hand:
        rest = None
        if rng.integers(2):
            rest = REST_IN_FRONT if rng.integers(2) else REST_AT_SIDE
        one_handed(clip, weak, rest, centre, width, rng)
    if how.edge_cut and rng.random() < how.edge_cut:
        if rng.integers(2):
            picture_edge(clip, centre, width, "bottom", float(rng.uniform(*BOTTOM_EDGE)))
        else:
            picture_edge(clip, centre, width, "top", float(rng.uniform(*TOP_EDGE)))
    if how.hand_miss:
        lose_hands_in_runs(clip, float(rng.uniform(0.0, how.hand_miss)), rng)
