"""Model input features from landmark sequences.

Every recogniser sees the same per-frame representation, whatever the source:

* **Landmark subset.** Both hands (21 points each), pose points 0-16 (face, shoulders,
  elbows, wrists) and the 40 lip points of the face mesh. The pretraining data was made
  with the legacy MediaPipe Holistic solution (468 face points, no iris) and has all of
  these points at the same indices. Pose 17-22 repeat the hand landmarks at lower
  precision, and the hips (23, 24) are usually outside a webcam or phone frame, where
  MediaPipe still outputs guessed positions. Only x and y are used; MediaPipe's z is not
  trained for depth and differs between the two backends.
* **Hand labels.** ``left_hand`` and ``right_hand`` are the signer's anatomical hands, in
  both the corpus cache and the pretraining files: each lies at the pose wrist of the same
  name (pose 15 is the left wrist, 16 the right). :func:`hand_side_agreement` measures this
  so that a backend that labels hands from the image side is caught before training.
* **Dominant hand.** The model always sees a right-dominant signer: a left-handed
  sign is mirrored (x -> -x, left and right parts swapped). Corpus tokens carry the hand
  they were annotated on, and only tokens annotated on the left hand alone are mirrored.
  Without an annotation (dictionary clips, live input) a clip is mirrored when its left hand
  moves more than its right; that rule suits an isolated sign signed from rest, not a token
  cut from continuous signing, where the other hand is often still moving from the last
  sign.
* **Image aspect.** MediaPipe gives x as a share of the image width and y as a share of
  its height. x is multiplied by width / height when a clip is stored, so both axes are in
  units of image height and a body has the same shape in landscape corpus video and in
  portrait phone video.
* **Normalisation.** Coordinates are centred on the shoulder midpoint and
  divided by the shoulder width, both taken as the median over the frames the model sees.
  Stores keep un-normalised points; normalisation and mirroring are applied to the window
  a model is given (:func:`prepare`), so a test clip is never shaped by frames outside it.
* **Missing points.** Points that were not detected stay NaN here; the model
  input layer replaces them with zero *and* receives a presence flag per part, so a missing
  hand is never mistaken for a hand at the shoulder midpoint.
* **Frame rate.** Sequences are resampled to the model frame rate from their
  timestamps, by nearest earlier frame, so no landmark position is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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

POSE_POINTS = list(range(17))
# Outer and inner lip contour of the 468-point face mesh.
# fmt: off
LIP_POINTS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415,
]
# fmt: on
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
    """True when the left hand moves more than the right."""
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
    """Centre on the shoulder midpoint and scale by the shoulder width.

    The reference is taken from ``points`` themselves; ``reference`` is used only when they
    have no frame with both shoulders. Returns None when neither gives a reference.
    """
    ref = shoulder_frame(points) or reference
    if ref is None:
        return None
    centre, width = ref
    return ((points - centre) / width).astype(np.float32)


def mirror_for_hands(hands: str | None) -> bool | None:
    """Whether an annotated token is mirrored: ``hands`` is the annotated hand (right, left
    or both). None when there is no annotation, so the motion rule decides."""
    return {"left": True, "right": False, "both": False}.get(hands or "")


def prepare(
    points: np.ndarray,
    reference: tuple[np.ndarray, float] | None = None,
    mirrored: bool | None = None,
) -> np.ndarray | None:
    """Model view of a window of stored points: normalise, then mirror to right-dominant.

    Uses only the frames of the window (``reference`` is a fallback for windows without
    shoulders), exactly as a live recogniser sees the frames it is given. ``mirrored`` comes
    from an annotation (:func:`mirror_for_hands`); None leaves it to :func:`left_dominant`.
    """
    norm = normalise(points, reference)
    if norm is None:
        return None
    if mirrored is None:
        mirrored = left_dominant(norm)
    return mirror(norm) if mirrored else norm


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
