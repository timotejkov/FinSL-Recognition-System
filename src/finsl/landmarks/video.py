"""Video input via OpenCV (FR-CAP-01)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import BackendError, DataFormatError, InputMissingError


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise BackendError(
            "OpenCV is not installed; install the landmark extras: pip install 'finsl[landmarks]'"
        ) from e
    return cv2


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    n_frames: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "fps": round(self.fps, 3),
            "width": self.width,
            "height": self.height,
            "n_frames": self.n_frames,
        }


def probe(path: Path) -> VideoInfo:
    if not path.is_file():
        raise InputMissingError(f"video not found: {path}")
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise DataFormatError(f"cannot open video: {path}")
        return VideoInfo(
            fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def crop_frame(frame: np.ndarray, crop: list[float] | None) -> np.ndarray:
    if not crop:
        return frame
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = crop
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise DataFormatError(f"invalid crop {crop}")
    return frame[int(round(y0 * h)) : int(round(y1 * h)), int(round(x0 * w)) : int(round(x1 * w))]


def iter_frames(path: Path, crop: list[float] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(timestamp_ms, rgb_frame)``; timestamps strictly increase."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise DataFormatError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    last = -1
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = (
                int(round(pos))
                if pos and pos > 0
                else (int(round(idx * 1000.0 / fps)) if fps > 0 else idx)
            )
            if t <= last:
                t = last + 1
            last = t
            idx += 1
            rgb = cv2.cvtColor(crop_frame(bgr, crop), cv2.COLOR_BGR2RGB)
            yield t, np.ascontiguousarray(rgb)
    finally:
        cap.release()
