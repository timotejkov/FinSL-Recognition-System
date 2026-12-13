"""Feature stores: preprocessed clips ready for training (FR-TRN-01).

A store is a directory holding every clip of one source after :func:`features.featurise`:

=================  =========================================================================
``store.json``     schema, feature layout, frame rate, item count, inputs and their hashes
``frames.f16``     all frames back to back, float16, shape (frames, N_POINTS, 2), NaN = missing
``items.jsonl``    one object per clip: offset and length in ``frames.f16``, label, signer,
                   fold, source, licence and, for corpus tokens, the annotated span
=================  =========================================================================

Corpus clips are cut with a margin of context around the annotation (``context_ms``) so
that training can jitter the boundaries; ``span`` gives the annotated frames inside the
clip, which is what evaluation uses.

Stores hold landmarks of identifiable recordings and inherit the licence of their source:
they stay on the controller's own machines like the cache they are built from.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..errors import DataFormatError, InputMissingError
from ..io_utils import sha256_file, utc_now, write_json
from . import features as F

SCHEMA = "finsl.feature-store/1"
LAYOUT = {
    "version": 1,
    "points": F.N_POINTS,
    "coords": ["x", "y"],
    "slices": {k: [v.start, v.stop] for k, v in F.SLICES.items()},
    "pose_points": F.POSE_POINTS,
    "lip_points": F.LIP_POINTS,
    "normalisation": "shoulder-midpoint-centre/shoulder-width-scale",
    "dominant_hand": "mirrored-to-right-by-wrist-motion",
}


@dataclass
class Store:
    root: Path
    meta: dict[str, Any]
    items: list[dict[str, Any]]
    frames: np.ndarray  # memory-mapped (frames, N_POINTS, 2) float16

    def clip(self, i: int) -> np.ndarray:
        it = self.items[i]
        return np.asarray(self.frames[it["offset"] : it["offset"] + it["length"]], np.float32)


def open_store(root: Path) -> Store:
    meta_p = root / "store.json"
    if not meta_p.is_file():
        raise InputMissingError(f"no feature store at {root}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise DataFormatError(f"{meta_p}: schema {meta.get('schema')!r}, expected {SCHEMA}")
    if meta.get("layout") != LAYOUT:
        raise DataFormatError(f"{meta_p}: feature layout differs from this code version")
    items = [json.loads(x) for x in (root / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    n = int(meta["frames"])
    frames = (
        np.memmap(root / "frames.f16", dtype=np.float16, mode="r", shape=(n, F.N_POINTS, 2))
        if n
        else np.zeros((0, F.N_POINTS, 2), np.float16)
    )
    if len(items) != meta["items"]:
        raise DataFormatError(
            f"{root}: items.jsonl has {len(items)} rows, store.json {meta['items']}"
        )
    return Store(root, meta, items, frames)


class StoreWriter:
    def __init__(self, root: Path, fps: float) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._frames = open(root / "frames.f16.tmp", "wb")  # noqa: SIM115
        self._items: list[dict[str, Any]] = []
        self._offset = 0

    def add(self, feats: np.ndarray, item: dict[str, Any]) -> None:
        arr = np.ascontiguousarray(feats, dtype=np.float16)
        self._frames.write(arr.tobytes())
        self._items.append({**item, "offset": self._offset, "length": int(len(arr))})
        self._offset += len(arr)

    def close(self, extra: dict[str, Any]) -> dict[str, Any]:
        self._frames.close()
        (self.root / "frames.f16.tmp").replace(self.root / "frames.f16")
        with open(self.root / "items.jsonl", "w", encoding="utf-8") as f:
            for it in self._items:
                f.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
        meta = {
            "schema": SCHEMA,
            "layout": LAYOUT,
            "fps": self.fps,
            "items": len(self._items),
            "frames": self._offset,
            "code_version": __version__,
            "generated_at": utc_now(),
            **extra,
        }
        write_json(self.root / "store.json", meta)
        return meta


# ------------------------------------------------------------------------ corpus clips


def _cache_raw(npz: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load one cache entry, keeping only the face points the features use."""
    with np.load(npz, allow_pickle=False) as z:
        t = z["t_ms"]
        parts = {
            "pose": z["pose"][:, :, :2],
            "left_hand": z["left_hand"][:, :, :2],
            "right_hand": z["right_hand"][:, :, :2],
            "lips": z["face"][:, F.LIP_POINTS, :2],
        }
    return t, parts


def build_corpus_store(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    out: Path,
    *,
    fps: float,
    context_ms: int,
    backend_meta: dict[str, Any],
    manifest_sha256: str,
    categories: Iterable[str] = ("lexical",),
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Featurise corpus tokens with a Signbank ID from the landmark cache."""
    from ..data.manifest import CORPUS_SOURCES
    from ..landmarks.cache import row_entry_path

    cats = set(categories)
    todo = [
        r
        for r in rows
        if r.get("source") in CORPUS_SOURCES and r.get("category") in cats and r.get("sign_id")
    ]
    by_unit: dict[Path, list[dict[str, Any]]] = {}
    missing = 0
    for r in todo:
        p = row_entry_path(cache_dir, r, backend_meta)
        if p is None or not p.is_file():
            missing += 1
            continue
        by_unit.setdefault(p, []).append(r)
    w = StoreWriter(out, fps)
    skipped = 0
    agreement: list[float] = []
    mirrored = 0
    for k, (path, unit_rows) in enumerate(sorted(by_unit.items())):
        t_ms, parts = _cache_raw(path)
        for r in sorted(unit_rows, key=lambda r: r["clip_id"]):
            lo = int(np.searchsorted(t_ms, r["start_ms"] - context_ms, side="left"))
            hi = int(np.searchsorted(t_ms, r["end_ms"] + context_ms, side="left"))
            raw = F.RawFrames(
                t_ms=t_ms[lo:hi],
                pose=parts["pose"][lo:hi],
                face=parts["lips"][lo:hi],
                left_hand=parts["left_hand"][lo:hi],
                right_hand=parts["right_hand"][lo:hi],
                face_is_lips=True,
            )
            res = F.featurise(raw, fps)
            if res is None:
                skipped += 1
                continue
            feats, was_mirrored = res
            t0 = int(t_ms[lo]) if hi > lo else 0
            s0 = int(np.floor((r["start_ms"] - t0) * fps / 1000.0 + 1e-9))
            s1 = int(np.ceil((r["end_ms"] - t0) * fps / 1000.0 - 1e-9))
            s0, s1 = max(0, s0), min(len(feats), max(s1, s0 + 1))
            if s1 <= s0:
                skipped += 1
                continue
            agr = F.hand_side_agreement(raw)
            if agr is not None:
                agreement.append(agr)
            mirrored += int(was_mirrored)
            w.add(
                feats,
                {
                    "clip_id": r["clip_id"],
                    "label": r["sign_id"],
                    "gloss": r.get("gloss"),
                    "signer_id": r.get("signer_id"),
                    "fold": r.get("fold"),
                    "source": r["source"],
                    "licence": r.get("licence"),
                    "camera_view": r.get("camera_view"),
                    "hands": r.get("hands"),
                    "category": r.get("category"),
                    "span": [s0, s1],
                    "mirrored": bool(was_mirrored),
                },
            )
        if progress and (k + 1) % 10 == 0:
            progress(f"[{k + 1}/{len(by_unit)}] units featurised")
    return w.close(
        {
            "source_kind": "corpus",
            "context_ms": context_ms,
            "inputs": {"manifest_sha256": manifest_sha256, "backend": backend_meta},
            "report": {
                "rows_selected": len(todo),
                "rows_without_landmarks": missing,
                "rows_unusable": skipped,
                "mirrored_items": mirrored,
                "hand_side_agreement_mean": round(float(np.mean(agreement)), 4)
                if agreement
                else None,
            },
        }
    )


# ---------------------------------------------------------------- pretraining (GISLR)

_GISLR_OFFSETS = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
_GISLR_POINTS = 543


def gislr_frames(table_bytes: bytes) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Parse one GISLR Parquet file into frame numbers and per-part (T, n, 2) arrays."""
    import pyarrow.parquet as pq

    tb = pq.read_table(
        io.BytesIO(table_bytes), columns=["frame", "type", "landmark_index", "x", "y"]
    )
    frame = tb.column("frame").to_numpy()
    typ = np.asarray(tb.column("type").to_pylist(), dtype=object)
    li = tb.column("landmark_index").to_numpy().astype(np.int64)
    x = tb.column("x").to_numpy(zero_copy_only=False).astype(np.float32)
    y = tb.column("y").to_numpy(zero_copy_only=False).astype(np.float32)
    frames, inv = np.unique(frame, return_inverse=True)
    off = np.zeros(len(typ), dtype=np.int64)
    known = np.zeros(len(typ), dtype=bool)
    for name, o in _GISLR_OFFSETS.items():
        m = typ == name
        off[m] = o
        known |= m
    col = off + li
    if (col[known] >= _GISLR_POINTS).any():
        raise DataFormatError("GISLR file has landmark indices beyond the legacy Holistic layout")
    arr = np.full((len(frames), _GISLR_POINTS, 2), np.nan, dtype=np.float32)
    arr[inv[known], col[known], 0] = x[known]
    arr[inv[known], col[known], 1] = y[known]
    parts = {
        "face": arr[:, 0:468],
        "left_hand": arr[:, 468:489],
        "pose": arr[:, 489:522],
        "right_hand": arr[:, 522:543],
    }
    return frames.astype(np.int64), parts


class _GislrSource:
    """GISLR data as the competition zip or as its extracted directory."""

    def __init__(self, src: Path) -> None:
        self.src = src
        self.zip: zipfile.ZipFile | None = None
        if src.is_file():
            self.zip = zipfile.ZipFile(src)
        elif not (src / "train.csv").is_file():
            raise InputMissingError(f"{src}: neither the GISLR zip nor a directory with train.csv")

    def read(self, name: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(name)
        return (self.src / name).read_bytes()

    def rows(self) -> Iterator[dict[str, str]]:
        import csv

        text = self.read("train.csv").decode("utf-8")
        yield from csv.DictReader(io.StringIO(text))


def build_gislr_store(
    src: Path,
    out: Path,
    *,
    fps: float,
    source_fps: float,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Featurise the Google Isolated Sign Language Recognition training files."""
    s = _GislrSource(src)
    labels = json.loads(s.read("sign_to_prediction_index_map.json").decode("utf-8"))
    w = StoreWriter(out, fps)
    skipped = n = 0
    agreement: list[float] = []
    mirrored = 0
    for n, row in enumerate(s.rows(), 1):
        if limit is not None and n > limit:
            n -= 1
            break
        frames, parts = gislr_frames(s.read(row["path"]))
        t_ms = np.round((frames - frames[0]) * 1000.0 / source_fps).astype(np.int64)
        raw = F.RawFrames(
            t_ms=t_ms,
            pose=parts["pose"],
            face=parts["face"],
            left_hand=parts["left_hand"],
            right_hand=parts["right_hand"],
        )
        res = F.featurise(raw, fps)
        if res is None:
            skipped += 1
            continue
        feats, was_mirrored = res
        agr = F.hand_side_agreement(raw)
        if agr is not None:
            agreement.append(agr)
        mirrored += int(was_mirrored)
        w.add(
            feats,
            {
                "clip_id": f"gislr:{row['participant_id']}:{row['sequence_id']}",
                "label": f"gislr:{row['sign']}",
                "signer_id": f"gislr-{row['participant_id']}",
                "fold": None,
                "source": "gislr",
                "licence": "CC-BY-4.0",
                "span": [0, int(len(feats))],
                "mirrored": bool(was_mirrored),
            },
        )
        if progress and n % 2000 == 0:
            progress(f"[{n}] GISLR sequences featurised")
    return w.close(
        {
            "source_kind": "pretraining",
            "source_fps": source_fps,
            "labels": sorted(f"gislr:{k}" for k in labels),
            "inputs": {
                "source": str(src),
                "source_sha256": sha256_file(src) if src.is_file() else None,
            },
            "report": {
                "rows_read": n,
                "rows_unusable": skipped,
                "mirrored_items": mirrored,
                "hand_side_agreement_mean": round(float(np.mean(agreement)), 4)
                if agreement
                else None,
            },
        }
    )
