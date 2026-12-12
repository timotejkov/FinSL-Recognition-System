"""Per-video landmark cache (FR-DAT-05).

Landmarks are extracted once per *unit*: one video file, or one cropped region of it when
a joint camera view shows two signers. The cache key is the SHA-256 of the video content,
the crop, the backend name and version, and the backend settings, so moving or renaming a
video does not trigger re-extraction, while a backend upgrade does.

Cache layout: ``<cache>/<key[:2]>/<key>.npz`` with a ``.json`` metadata sidecar.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import DataFormatError, FinslError, InputMissingError
from ..io_utils import canonical_json, sha256_file, sha256_text
from .backends import Backend
from .format import LandmarkSequence
from .video import iter_frames, probe


@dataclass(frozen=True)
class Unit:
    video_sha256: str
    video_path: Path
    crop: tuple[float, ...] | None
    camera_view: str


def cache_key(
    video_sha256: str,
    crop: tuple[float, ...] | None,
    backend_name: str,
    backend_version: str,
    backend_config: dict[str, Any],
) -> str:
    return sha256_text(
        canonical_json(
            {
                "video_sha256": video_sha256,
                "crop": list(crop) if crop else None,
                "backend": backend_name,
                "backend_version": backend_version,
                "backend_config": backend_config,
            }
        )
    )


def entry_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / f"{key}.npz"


def row_entry_path(
    cache_dir: Path, row: dict[str, Any], backend_meta: dict[str, Any]
) -> Path | None:
    """Cache file for a manifest row under a given backend, or None if the row has no video."""
    sha = row.get("video_sha256")
    if not sha:
        return None
    crop = tuple(row["crop"]) if row.get("crop") else None
    key = cache_key(
        sha, crop, backend_meta["name"], backend_meta["version"], backend_meta["config"]
    )
    return entry_path(cache_dir, key)


def units_from_manifest(
    rows: list[dict[str, Any]], resolve: Callable[[dict[str, Any]], Path | None]
) -> tuple[list[Unit], int]:
    units: dict[tuple[str, tuple[float, ...] | None], Unit] = {}
    no_video = 0
    for r in rows:
        sha = r.get("video_sha256")
        path = resolve(r)
        if not sha or path is None:
            no_video += 1
            continue
        crop = tuple(r["crop"]) if r.get("crop") else None
        units.setdefault((sha, crop), Unit(sha, path, crop, r.get("camera_view", "unknown")))
    return [units[k] for k in sorted(units, key=lambda k: (k[0], k[1] or ()))], no_video


def extract_units(
    units: list[Unit],
    cache_dir: Path,
    backend: Backend,
    *,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    meta_backend: dict[str, Any] = {
        "name": backend.name,
        "version": backend.version,
        "config": backend.config(),
    }
    summary: dict[str, Any] = {
        "schema": "finsl.extract/1",
        "videos_total": len(units),
        "extracted": 0,
        "cached": 0,
        "failed": 0,
        "skipped_no_video": 0,
        "backend": meta_backend,
        "failures": [],
        "seconds": 0.0,
        "frames": 0,
    }
    hashes: dict[Path, str] = {}
    t0 = time.perf_counter()
    for i, u in enumerate(units, 1):
        key = cache_key(
            u.video_sha256, u.crop, backend.name, backend.version, meta_backend["config"]
        )
        path = entry_path(cache_dir, key)
        if not force and path.is_file() and path.with_suffix(".json").is_file():
            summary["cached"] += 1
            continue
        try:
            if not u.video_path.is_file():
                raise InputMissingError(f"video not found: {u.video_path}")
            # The cache key is the manifest's hash: landmarks of a changed or swapped file
            # must never be stored under it.
            actual = hashes.get(u.video_path) or sha256_file(u.video_path)
            hashes[u.video_path] = actual
            if actual != u.video_sha256:
                raise DataFormatError(
                    f"{u.video_path}: SHA-256 {actual} differs from the manifest's "
                    f"{u.video_sha256}; re-import the source"
                )
            info = probe(u.video_path)
            seq = backend.process(iter_frames(u.video_path, list(u.crop) if u.crop else None))
            seq.meta = {
                "cache_key": key,
                "video_sha256": u.video_sha256,
                "video_name": u.video_path.name,
                "crop": list(u.crop) if u.crop else None,
                "camera_view": u.camera_view,
                "video": info.as_dict(),
                "backend": meta_backend,
            }
            seq.save(path)
            summary["extracted"] += 1
            summary["frames"] += seq.n_frames
            if progress:
                progress(f"[{i}/{len(units)}] {u.video_path.name}: {seq.n_frames} frames")
        except FinslError as e:
            summary["failed"] += 1
            summary["failures"].append({"video_path": str(u.video_path), "error": str(e)})
    summary["seconds"] = round(time.perf_counter() - t0, 3)
    return summary


def load_for_row(
    cache_dir: Path, row: dict[str, Any], backend_meta: dict[str, Any]
) -> LandmarkSequence | None:
    p = row_entry_path(cache_dir, row, backend_meta)
    if p is None or not p.is_file():
        return None
    return LandmarkSequence.load(p)


def find_backend_meta(cache_dir: Path) -> list[dict[str, Any]]:
    """Distinct backend descriptions present in a cache directory."""
    import json

    seen: dict[str, dict[str, Any]] = {}
    for meta_path in sorted(cache_dir.glob("*/*.json")):
        try:
            b = json.loads(meta_path.read_text(encoding="utf-8")).get("backend")
        except (OSError, ValueError):
            continue
        if isinstance(b, dict):
            seen.setdefault(canonical_json(b), b)
    return list(seen.values())
