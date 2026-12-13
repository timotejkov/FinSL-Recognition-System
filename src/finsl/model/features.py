"""Model input features from landmark sequences (PRD section 6.2).

Every recogniser sees the same per-frame representation, whatever the source:

* **Landmark subset (FR-PRE-03).** Both hands (21 points each), the upper-body pose points
  0-24 and the 40 lip points of the face mesh: the subset shared by the Holistic Landmarker
  and the legacy Holistic files of the pretraining data (``phase0.compat``). Only x and y
  are used; MediaPipe's z is not trained for depth and differs between the two backends.
* **Hand labels.** ``left_hand`` and ``right_hand`` are the signer's anatomical hands, in
  both the corpus cache and the pretraining files: each lies at the pose wrist of the same
  name (pose 15 is the left wrist, 16 the right). :func:`hand_side_agreement` measures this
  so that a backend that labels hands from the image side is caught before training.
* **Dominant hand (FR-CAP-04).** A sequence whose left hand moves more than its right is
  mirrored (x -> -x, left and right parts swapped), so the model always sees a
  right-dominant signer. The rule uses only the landmarks, so it applies unchanged to live
  input, where no annotation says which hand is dominant.
* **Normalisation (FR-PRE-01).** Coordinates are centred on the shoulder midpoint and
  divided by the shoulder width, both taken as the median over the sequence's frames.
* **Missing points (FR-PRE-02).** Points that were not detected stay NaN here; the model
  input layer replaces them with zero *and* receives a presence flag per part, so a missing
  hand is never mistaken for a hand at the shoulder midpoint.
* **Frame rate (FR-PRE-04).** Sequences are resampled to the model frame rate from their
  timestamps, by nearest earlier frame, so no landmark position is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..phase0.compat import LIPS, UPPER_BODY_POSE

N_HAND = 21
# Pairs of mirror-image points, used to swap sides when a sequence is mirrored.
POSE_MIRROR_PAIRS = [
    (1, 4),
    (2, 5),
    (3, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
    (19, 20),
    (21, 22),
    (23, 24),
]
LIP_MIRROR_PAIRS = [
    (61, 291),
    (146, 375),
    (91, 321),
    (181, 405),
    (84, 314),
    (185, 409),
    (40, 270),
    (39, 269),
    (37, 267),
    (78, 308),
    (95, 324),
    (88, 318),
    (178, 402),
    (87, 317),
    (191, 415),
    (80, 310),
    (81, 311),
    (82, 312),
]

POSE_POINTS = list(UPPER_BODY_POSE)
LIP_POINTS = list(LIPS)
# Feature layout: right hand, left hand, pose subset, lips.
SLICES = {
    "right_hand": slice(0, N_HAND),
    "left_hand": slice(N_HAND, 2 * N_HAND),
    "pose": slice(2 * N_HAND, 2 * N_HAND + len(POSE_POINTS)),
    "lips": slice(2 * N_HAND + len(POSE_POINTS), 2 * N_HAND + len(POSE_POINTS) + len(LIP_POINTS)),
}
N_POINTS = SLICES["lips"].stop
PRESENCE_PARTS = ("right_hand", "left_hand", "pose", "lips")
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16


def _mirror_index() -> np.ndarray:
    """Permutation of the feature points that swaps every point with its mirror image."""
    perm = np.arange(N_POINTS)
    rh, lh = SLICES["right_hand"], SLICES["left_hand"]
    perm[rh] = np.arange(lh.start, lh.stop)
    perm[lh] = np.arange(rh.start, rh.stop)
    for pairs, points, sl in (
        (POSE_MIRROR_PAIRS, POSE_POINTS, SLICES["pose"]),
        (LIP_MIRROR_PAIRS, LIP_POINTS, SLICES["lips"]),
    ):
        pos = {p: sl.start + i for i, p in enumerate(points)}
        for a, b in pairs:
            if a in pos and b in pos:
                perm[pos[a]], perm[pos[b]] = pos[b], pos[a]
    return perm


MIRROR_INDEX = _mirror_index()


@dataclass
class RawFrames:
    """Landmarks of one clip in source layout: arrays of shape (T, points, >=2), NaN = missing."""

    t_ms: np.ndarray
    pose: np.ndarray  # (T, 33, >=2)
    face: np.ndarray  # (T, >=468, >=2) or lips only (T, 40, >=2) when ``face_is_lips``
    left_hand: np.ndarray  # (T, 21, >=2)
    right_hand: np.ndarray  # (T, 21, >=2)
    face_is_lips: bool = False


def select_points(raw: RawFrames) -> np.ndarray:
    """Return (T, N_POINTS, 2) float32 in the feature layout, image coordinates, NaN = missing."""
    t = len(raw.t_ms)
    out = np.full((t, N_POINTS, 2), np.nan, dtype=np.float32)
    out[:, SLICES["right_hand"]] = raw.right_hand[:, :, :2]
    out[:, SLICES["left_hand"]] = raw.left_hand[:, :, :2]
    out[:, SLICES["pose"]] = raw.pose[:, POSE_POINTS, :2]
    lips = raw.face[:, :, :2] if raw.face_is_lips else raw.face[:, LIP_POINTS, :2]
    out[:, SLICES["lips"]] = lips
    return out


def hand_side_agreement(raw: RawFrames) -> float | None:
    """Share of frames in which each detected hand is nearer its own pose wrist than the other.

    1.0 means the hand labels are anatomical and agree with the pose; values near 0 mean a
    backend labelled the hands from the image side. None when no frame has a hand and wrists.
    """
    agree = total = 0
    for hand, own, other in (
        (raw.left_hand, L_WRIST, R_WRIST),
        (raw.right_hand, R_WRIST, L_WRIST),
    ):
        h = hand[:, 0, :2]
        d_own = np.linalg.norm(h - raw.pose[:, own, :2], axis=1)
        d_other = np.linalg.norm(h - raw.pose[:, other, :2], axis=1)
        ok = np.isfinite(d_own) & np.isfinite(d_other)
        agree += int((d_own[ok] < d_other[ok]).sum())
        total += int(ok.sum())
    return agree / total if total else None


def hand_motion(points: np.ndarray, part: str) -> float:
    """Total wrist path length of one hand over the frames in which it is detected."""
    w = points[:, SLICES[part].start, :]
    ok = np.isfinite(w[:, 0])
    if ok.sum() < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(w[ok], axis=0), axis=1).sum())


def left_dominant(points: np.ndarray) -> bool:
    """True when the left hand moves more than the right (FR-CAP-04)."""
    return hand_motion(points, "left_hand") > hand_motion(points, "right_hand")


def mirror(points: np.ndarray) -> np.ndarray:
    """Mirror a feature array (T, N_POINTS, 2) in normalised coordinates (x -> -x)."""
    out = points[:, MIRROR_INDEX].copy()
    out[..., 0] = -out[..., 0]
    return out


def normalise(points: np.ndarray) -> np.ndarray | None:
    """Centre on the shoulder midpoint and scale by the shoulder width (FR-PRE-01).

    Returns None when no frame has both shoulders, since the clip then has no reference.
    """
    sl = SLICES["pose"]
    li = sl.start + POSE_POINTS.index(L_SHOULDER)
    ri = sl.start + POSE_POINTS.index(R_SHOULDER)
    ls, rs = points[:, li], points[:, ri]
    ok = np.isfinite(ls[:, 0]) & np.isfinite(rs[:, 0])
    if not ok.any():
        return None
    centre = np.median((ls[ok] + rs[ok]) / 2.0, axis=0)
    width = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
    if not np.isfinite(width) or width < 1e-4:
        return None
    return ((points - centre) / width).astype(np.float32)


def resample(points: np.ndarray, t_ms: np.ndarray, fps: float) -> np.ndarray:
    """Resample to ``fps`` by taking, for each output instant, the latest frame at or before it."""
    if len(t_ms) == 0:
        return points[:0]
    t0, t1 = int(t_ms[0]), int(t_ms[-1])
    n = max(1, int(np.floor((t1 - t0) * fps / 1000.0)) + 1)
    grid = t0 + np.arange(n) * (1000.0 / fps)
    idx = np.searchsorted(t_ms, grid, side="right") - 1
    return points[np.clip(idx, 0, len(t_ms) - 1)]


def featurise(raw: RawFrames, fps: float) -> tuple[np.ndarray, bool] | None:
    """Full preprocessing: subset, resample, normalise, mirror to right-dominant.

    Returns ``(features, mirrored)`` with features (T', N_POINTS, 2) float32, NaN = missing,
    or None when the clip has no usable frames.
    """
    if len(raw.t_ms) == 0:
        return None
    pts = select_points(raw)
    pts = resample(pts, np.asarray(raw.t_ms, dtype=np.int64), fps)
    norm = normalise(pts)
    if norm is None:
        return None
    mirrored = left_dominant(norm)
    if mirrored:
        norm = mirror(norm)
    return norm, mirrored


def presence(points: np.ndarray) -> np.ndarray:
    """(T, len(PRESENCE_PARTS)) bool: part detected in the frame (its first point is finite)."""
    return np.stack([np.isfinite(points[:, SLICES[p].start, 0]) for p in PRESENCE_PARTS], axis=1)
