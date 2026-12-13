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
* **Dominant hand (FR-CAP-04).** A window whose left hand moves more than its right is
  mirrored (x -> -x, left and right parts swapped), so the model always sees a
  right-dominant signer. The rule uses only the landmarks, so it applies unchanged to live
  input, where no annotation says which hand is dominant.
* **Image aspect.** MediaPipe gives x as a share of the image width and y as a share of
  its height. x is multiplied by width / height when a clip is stored, so both axes are in
  units of image height and a body has the same shape in landscape corpus video and in
  portrait phone video.
* **Normalisation (FR-PRE-01).** Coordinates are centred on the shoulder midpoint and
  divided by the shoulder width, both taken as the median over the frames the model sees.
  Stores keep un-normalised points; normalisation and mirroring are applied to the window
  a model is given (:func:`prepare`), so a test clip is never shaped by frames outside it.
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
# Face-mesh points for the face shape ratio: outer eye corners, nose bridge, chin.
FACE_EYE_OUTER = (33, 263)
FACE_BRIDGE, FACE_CHIN = 168, 152
FACE_RATIO_POINTS = (*FACE_EYE_OUTER, FACE_BRIDGE, FACE_CHIN)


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


def shoulder_frame(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Median shoulder midpoint and shoulder width, or None when no frame has both shoulders."""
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
    return centre.astype(np.float32), width


def normalise(
    points: np.ndarray, reference: tuple[np.ndarray, float] | None = None
) -> np.ndarray | None:
    """Centre on the shoulder midpoint and scale by the shoulder width (FR-PRE-01).

    The reference is taken from ``points`` themselves; ``reference`` is used only when they
    have no frame with both shoulders. Returns None when neither gives a reference.
    """
    ref = shoulder_frame(points) or reference
    if ref is None:
        return None
    centre, width = ref
    return ((points - centre) / width).astype(np.float32)


def prepare(
    points: np.ndarray, reference: tuple[np.ndarray, float] | None = None
) -> np.ndarray | None:
    """Model view of a window of stored points: normalise, then mirror to right-dominant.

    Uses only the frames of the window (``reference`` is a fallback for windows without
    shoulders), exactly as a live recogniser sees the frames it is given.
    """
    norm = normalise(points, reference)
    if norm is None:
        return None
    return mirror(norm) if left_dominant(norm) else norm


def face_shape_ratio(face: np.ndarray) -> float | None:
    """Median over frames of (nose bridge to chin) / (outer eye corner distance).

    ``face`` is (T, >=468, >=2) in the units of the input. In units of image height the ratio
    is a property of faces; on raw MediaPipe coordinates it is that times width / height,
    which is how the aspect of a dataset with unknown image size is estimated.
    """
    if face.shape[1] < 468 or len(face) == 0:
        return None
    a, b = face[:, FACE_EYE_OUTER[0], :2], face[:, FACE_EYE_OUTER[1], :2]
    horiz = np.abs(a[:, 0] - b[:, 0])
    vert = np.abs(face[:, FACE_CHIN, 1] - face[:, FACE_BRIDGE, 1])
    ok = np.isfinite(horiz) & np.isfinite(vert) & (horiz > 1e-4)
    if not ok.any():
        return None
    return float(np.median(vert[ok] / horiz[ok]))


def resample(points: np.ndarray, t_ms: np.ndarray, fps: float) -> np.ndarray:
    """Resample to ``fps`` by taking, for each output instant, the latest frame at or before it."""
    if len(t_ms) == 0:
        return points[:0]
    t0, t1 = int(t_ms[0]), int(t_ms[-1])
    n = max(1, int(np.floor((t1 - t0) * fps / 1000.0)) + 1)
    grid = t0 + np.arange(n) * (1000.0 / fps)
    idx = np.searchsorted(t_ms, grid, side="right") - 1
    return points[np.clip(idx, 0, len(t_ms) - 1)]


def featurise(raw: RawFrames, fps: float, aspect: float) -> np.ndarray | None:
    """Stored form of a clip: subset, aspect-corrected, resampled; not normalised.

    ``aspect`` is the image width / height. Returns (T', N_POINTS, 2) float32, NaN = missing,
    or None when the clip has no frame with both shoulders (no normalisation reference).
    """
    if len(raw.t_ms) == 0:
        return None
    if not (np.isfinite(aspect) and aspect > 0):
        raise ValueError(f"invalid image aspect {aspect}")
    pts = select_points(raw)
    pts[..., 0] *= np.float32(aspect)
    pts = resample(pts, np.asarray(raw.t_ms, dtype=np.int64), fps)
    if shoulder_frame(pts) is None:
        return None
    return pts


def presence(points: np.ndarray) -> np.ndarray:
    """(T, len(PRESENCE_PARTS)) bool: part detected in the frame (its first point is finite)."""
    return np.stack([np.isfinite(points[:, SLICES[p].start, 0]) for p in PRESENCE_PARTS], axis=1)
