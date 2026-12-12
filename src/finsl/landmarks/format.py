"""In-memory and on-disk format of a landmark sequence.

One sequence holds every frame of one video (or one cropped region of it). Coordinates are
normalised image coordinates as returned by MediaPipe (x, y in [0, 1] of the processed
image, z relative). A part that was not detected in a frame is NaN in every coordinate and
``False`` in its presence mask, never zero (FR-PRE-02).

On disk a sequence is one ``.npz`` file (NumPy arrays only, loaded with
``allow_pickle=False``) plus a ``.json`` sidecar with its metadata.

=================  ===================  ==========================================
Array              Shape                Content
=================  ===================  ==========================================
``t_ms``           (T,)  int64          frame timestamp in milliseconds
``pose``           (T, 33, 4) float32   x, y, z, visibility
``face``           (T, 478, 3) float32  x, y, z
``left_hand``      (T, 21, 3) float32   x, y, z of the signer's left hand
``right_hand``     (T, 21, 3) float32   x, y, z of the signer's right hand
``<part>_present`` (T,)  bool           part detected in the frame
=================  ===================  ==========================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import DataFormatError
from ..io_utils import atomic_write_bytes

FORMAT = "finsl.landmarks/1"
PARTS: dict[str, tuple[int, int]] = {
    "pose": (33, 4),
    "face": (478, 3),
    "left_hand": (21, 3),
    "right_hand": (21, 3),
}


@dataclass
class LandmarkSequence:
    t_ms: np.ndarray
    parts: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.t_ms)
        for name, (points, dims) in PARTS.items():
            arr = self.parts.get(name)
            if arr is None:
                raise DataFormatError(f"landmark sequence lacks part {name!r}")
            if arr.shape != (n, points, dims):
                raise DataFormatError(
                    f"part {name}: shape {arr.shape}, expected {(n, points, dims)}"
                )

    @property
    def n_frames(self) -> int:
        return len(self.t_ms)

    def present(self, part: str) -> np.ndarray:
        """Boolean mask of frames in which ``part`` was detected."""
        return ~np.isnan(self.parts[part][:, 0, 0])

    @classmethod
    def empty(cls, meta: dict[str, Any] | None = None) -> LandmarkSequence:
        return cls(
            t_ms=np.zeros(0, dtype=np.int64),
            parts={k: np.zeros((0, p, d), dtype=np.float32) for k, (p, d) in PARTS.items()},
            meta=dict(meta or {}),
        )

    def slice_ms(self, start_ms: int, end_ms: int | None) -> LandmarkSequence:
        """Frames with ``start_ms <= t < end_ms`` (to the end when ``end_ms`` is None)."""
        lo = int(np.searchsorted(self.t_ms, start_ms, side="left"))
        hi = (
            self.n_frames
            if end_ms is None
            else int(np.searchsorted(self.t_ms, end_ms, side="left"))
        )
        return LandmarkSequence(
            t_ms=self.t_ms[lo:hi],
            parts={k: v[lo:hi] for k, v in self.parts.items()},
            meta=self.meta,
        )

    def save(self, npz_path: Path) -> None:
        import io

        buf = io.BytesIO()
        arrays: dict[str, np.ndarray] = {"t_ms": self.t_ms.astype(np.int64)}
        for k, v in self.parts.items():
            arrays[k] = v.astype(np.float32)
        np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
        atomic_write_bytes(npz_path, buf.getvalue())
        meta = {"format": FORMAT, **self.meta, "n_frames": self.n_frames}
        atomic_write_bytes(
            npz_path.with_suffix(".json"),
            (json.dumps(meta, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode(),
        )

    @classmethod
    def load(cls, npz_path: Path) -> LandmarkSequence:
        meta_path = npz_path.with_suffix(".json")
        if not npz_path.is_file() or not meta_path.is_file():
            raise DataFormatError(f"incomplete cache entry: {npz_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format") != FORMAT:
            raise DataFormatError(f"{meta_path}: format {meta.get('format')!r}, expected {FORMAT}")
        with np.load(npz_path, allow_pickle=False) as z:
            t = z["t_ms"]
            parts = {k: z[k] for k in PARTS}
        return cls(t_ms=t, parts=parts, meta=meta)
