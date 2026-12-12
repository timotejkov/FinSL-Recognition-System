"""Landmark compatibility between the Holistic Landmarker and pretraining files.

The Google Isolated Sign Language Recognition data (from PopSign ASL) is distributed as
Parquet files with one row per (frame, type, landmark_index) and columns ``frame``,
``type`` (face, left_hand, pose, right_hand), ``landmark_index``, ``x``, ``y``, ``z``. It was
produced with the legacy MediaPipe Holistic solution: 468 face points (no iris), 33 pose
points, 21 per hand. The Holistic Landmarker returns 478 face points; the first 468 follow
the same face-mesh topology and the last 10 are iris points.

The shared subset is therefore: both hands, the upper-body pose points, and the face-mesh
points present in the reference file. Lips (a subset of the face mesh) are required because
FinSL mouthing carries meaning (PRD section 5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import BackendError, DataFormatError

HOLISTIC_COUNTS = {"face": 478, "pose": 33, "left_hand": 21, "right_hand": 21}
UPPER_BODY_POSE = list(range(0, 25))  # face, shoulders, arms, hands and hips; no legs
# Outer and inner lip contour of the 468-point face mesh.
LIPS = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    78,
    95,
    88,
    178,
    87,
    14,
    317,
    402,
    318,
    324,
    308,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
]


def reference_indices(path: Path) -> dict[str, set[int]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise BackendError("pyarrow is needed to read Parquet: pip install 'finsl[compat]'") from e
    try:
        table = pq.read_table(path, columns=["type", "landmark_index"])
    except Exception as e:  # pyarrow raises several types for bad files
        raise DataFormatError(f"{path}: cannot read as GISLR Parquet: {e}") from e
    types = table.column("type").to_pylist()
    idx = table.column("landmark_index").to_pylist()
    out: dict[str, set[int]] = {}
    for t, i in zip(types, idx, strict=False):
        out.setdefault(str(t), set()).add(int(i))
    return out


def compare_with_holistic(path: Path) -> dict[str, Any]:
    ref = reference_indices(path)
    shared: dict[str, list[int]] = {}
    for part, n in HOLISTIC_COUNTS.items():
        shared[part] = sorted(i for i in ref.get(part, set()) if i < n)
    pose_upper = sorted(set(shared["pose"]) & set(UPPER_BODY_POSE))
    lips = sorted(set(shared["face"]) & set(LIPS))
    missing = []
    if len(shared["left_hand"]) < 21:
        missing.append("left_hand")
    if len(shared["right_hand"]) < 21:
        missing.append("right_hand")
    if len(pose_upper) < len(UPPER_BODY_POSE):
        missing.append("pose_upper_body")
    if len(lips) < len(LIPS):
        missing.append("lips")
    subset = {
        "left_hand": shared["left_hand"],
        "right_hand": shared["right_hand"],
        "pose": pose_upper,
        "face": lips,
    }
    return {
        "reference_counts": {k: len(v) for k, v in sorted(ref.items())},
        "holistic_counts": HOLISTIC_COUNTS,
        "subset": subset,
        # Points present in both layouts, per part; "subset" is what the models use.
        "shared_points": {k: len(v) for k, v in shared.items()},
        "subset_size": sum(len(v) for v in subset.values()),
        "missing_required": missing,
    }
