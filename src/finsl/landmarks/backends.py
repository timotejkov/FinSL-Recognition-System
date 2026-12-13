"""Landmark backends.

A backend turns RGB frames into a :class:`LandmarkSequence`. The production backend is
MediaPipe Holistic Landmarker (FR-CAP-02). ``synthetic`` is a deterministic stand-in for
tests and CI, which need neither the native MediaPipe wheel nor real video content.

Each backend reports a ``name``, ``version`` and ``config`` dictionary; all three enter
the cache key, so a different backend version or setting never reuses old landmarks
(FR-CAP-05).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..errors import BackendError, ConfigError
from ..io_utils import atomic_write_bytes, sha256_file
from .format import PARTS, LandmarkSequence

HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)
# Pinned so that the cache key and released results refer to one exact model file.
HOLISTIC_MODEL_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"


def default_model_path() -> Path:
    env = os.environ.get("FINSL_HOLISTIC_MODEL")
    if env:
        return Path(env)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "finsl" / "holistic_landmarker.task"


def fetch_model(dest: Path | None = None, url: str = HOLISTIC_MODEL_URL) -> Path:
    """Download the Holistic Landmarker model and verify its pinned SHA-256 (NFR-SEC-01)."""
    dest = dest or default_model_path()
    if dest.is_file() and sha256_file(dest) == HOLISTIC_MODEL_SHA256:
        return dest
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != HOLISTIC_MODEL_SHA256:
        raise BackendError(
            f"downloaded model has SHA-256 {digest}, expected {HOLISTIC_MODEL_SHA256}; "
            "the published model changed, so update the pin deliberately"
        )
    atomic_write_bytes(dest, data)
    return dest


class Backend(Protocol):
    name: str
    version: str

    def config(self) -> dict[str, Any]: ...

    def process(self, frames: Iterable[tuple[int, np.ndarray]]) -> LandmarkSequence: ...


def _nan(points: int, dims: int) -> np.ndarray:
    return np.full((points, dims), np.nan, dtype=np.float32)


class MediaPipeHolisticBackend:
    name = "mediapipe-holistic"

    def __init__(self, cfg: dict[str, Any]):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
        except ImportError as e:
            raise BackendError(
                "MediaPipe is not installed; install the landmark extras: pip install 'finsl[landmarks]'"
            ) from e
        self._mp, self._vision, self._base_options = mp, vision, BaseOptions
        self.version = f"mediapipe-{mp.__version__}"
        model = Path(cfg.get("model_path") or default_model_path())
        if not model.is_file():
            raise BackendError(
                f"Holistic Landmarker model not found at {model}; run `finsl landmarks fetch-model`"
            )
        self.model_path = model
        self.model_sha256 = sha256_file(model)
        self.cfg = {
            "min_face_detection_confidence": float(cfg["min_face_detection_confidence"]),
            "min_pose_detection_confidence": float(cfg["min_pose_detection_confidence"]),
            "min_hand_landmarks_confidence": float(cfg["min_hand_landmarks_confidence"]),
            "swap_hands": bool(cfg.get("swap_hands", False)),
        }

    def config(self) -> dict[str, Any]:
        return {"model_sha256": self.model_sha256, **self.cfg}

    def _landmarker(self) -> Any:
        v = self._vision
        opts = v.HolisticLandmarkerOptions(
            base_options=self._base_options(model_asset_path=str(self.model_path)),
            running_mode=v.RunningMode.VIDEO,
            min_face_detection_confidence=self.cfg["min_face_detection_confidence"],
            min_pose_detection_confidence=self.cfg["min_pose_detection_confidence"],
            min_hand_landmarks_confidence=self.cfg["min_hand_landmarks_confidence"],
        )
        return v.HolisticLandmarker.create_from_options(opts)

    def stream(
        self, frames: Iterable[tuple[int, np.ndarray]]
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Landmarks of each frame as it arrives: (t_ms, arrays by part, NaN = missing).

        Timestamps must increase. :meth:`process` is this, collected into a sequence.
        """
        mp = self._mp
        # MediaPipe names hands from the signer's point of view; swap_hands exists in case a
        # backend version reports them from the camera's point of view instead.
        lh, rh = (
            ("right_hand", "left_hand") if self.cfg["swap_hands"] else ("left_hand", "right_hand")
        )
        with self._landmarker() as lm:
            for t, rgb in frames:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = lm.detect_for_video(image, int(t))
                yield (
                    int(t),
                    {
                        "pose": _to_array(res.pose_landmarks, 33, 4),
                        "face": _to_array(res.face_landmarks, 478, 3),
                        lh: _to_array(res.left_hand_landmarks, 21, 3),
                        rh: _to_array(res.right_hand_landmarks, 21, 3),
                    },
                )

    def process(self, frames: Iterable[tuple[int, np.ndarray]]) -> LandmarkSequence:
        ts: list[int] = []
        out: dict[str, list[np.ndarray]] = {k: [] for k in PARTS}
        for t, parts in self.stream(frames):
            ts.append(t)
            for k in PARTS:
                out[k].append(parts[k])
        return _stack(ts, out)


def _to_array(landmarks: Any, points: int, dims: int) -> np.ndarray:
    if not landmarks:
        return _nan(points, dims)
    # The Tasks API returns a list of landmarks, or a list with one list per detected person.
    seq = landmarks[0] if isinstance(landmarks[0], (list, tuple)) else landmarks
    if len(seq) != points:
        raise BackendError(f"backend returned {len(seq)} points, expected {points}")
    arr = np.empty((points, dims), dtype=np.float32)
    for i, p in enumerate(seq):
        arr[i, 0], arr[i, 1], arr[i, 2] = p.x, p.y, p.z
        if dims == 4:
            vis = getattr(p, "visibility", None)
            arr[i, 3] = np.nan if vis is None else vis
    return arr


def _stack(ts: list[int], out: dict[str, list[np.ndarray]]) -> LandmarkSequence:
    if not ts:
        return LandmarkSequence.empty()
    return LandmarkSequence(
        t_ms=np.asarray(ts, dtype=np.int64),
        parts={k: np.stack(v).astype(np.float32) for k, v in out.items()},
    )


class SyntheticBackend:
    """Deterministic landmarks derived from frame content, for tests and CI.

    Each part is "detected" in a frame when the frame's mean intensity in a fixed region
    exceeds a threshold, so test videos can control presence by drawing bright regions:
    left third -> left hand, right third -> right hand, top band -> face, whole frame -> pose.
    """

    name = "synthetic"
    version = "1"

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.threshold = float((cfg or {}).get("synthetic_threshold", 64.0))

    def config(self) -> dict[str, Any]:
        return {"threshold": self.threshold}

    def process(self, frames: Iterable[tuple[int, np.ndarray]]) -> LandmarkSequence:
        ts: list[int] = []
        out: dict[str, list[np.ndarray]] = {k: [] for k in PARTS}
        for t, rgb in frames:
            h, w = rgb.shape[:2]
            gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
            regions = {
                "pose": gray,
                "face": gray[: max(1, h // 4)],
                "right_hand": gray[:, : max(1, w // 3)],  # signer's right is image left
                "left_hand": gray[:, w - max(1, w // 3) :],
            }
            ts.append(int(t))
            for part, (points, dims) in PARTS.items():
                if float(regions[part].mean()) >= self.threshold:
                    base = np.linspace(0.1, 0.9, points * dims, dtype=np.float32).reshape(
                        points, dims
                    )
                    out[part].append(base)
                else:
                    out[part].append(_nan(points, dims))
        return _stack(ts, out)


def make_backend(cfg: dict[str, Any]) -> Backend:
    name = cfg.get("backend", "mediapipe-holistic")
    if name == "mediapipe-holistic":
        return MediaPipeHolisticBackend(cfg)
    if name == "synthetic":
        return SyntheticBackend(cfg)
    raise ConfigError(f"unknown landmark backend {name!r}; known: mediapipe-holistic, synthetic")
