"""Feature stores: preprocessed clips ready for training.

A store is a directory holding every clip of one source after :func:`features.featurise`
(point subset, x in units of image height, resampled; not yet normalised or mirrored):

=================  =========================================================================
``store.json``     schema, feature layout, frame rate, item count, inputs and their hashes
``frames.f16``     all frames back to back, float16, shape (frames, N_POINTS, 2), NaN = missing
``items.jsonl``    one object per clip: offset and length in ``frames.f16``, label, signer,
                   fold, source, licence and the annotated span
=================  =========================================================================

Corpus clips are cut with a margin of context around the annotation (``context_ms``) so
that training can jitter the boundaries; ``span`` gives the annotated frames inside the
clip, which is what evaluation uses. A dictionary clip is stored whole and has no
annotation: the signer starts and ends at rest, and its ``span`` is the stretch with a hand
away from rest as the live demo's segmenter cuts it (``segment.signing_span``). A
dictionary clip in which it finds no sign is left out.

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
from . import features
from .segment import signing_span, span_rule

SCHEMA = "finsl.feature-store/1"
LAYOUT = {
    "version": 3,
    "points": features.N_POINTS,
    "coords": ["x", "y"],
    "units": "image-height (x scaled by width/height)",
    "slices": {k: [v.start, v.stop] for k, v in features.SLICES.items()},
    "pose_points": features.POSE_POINTS,
    "lip_points": features.LIP_POINTS,
    "normalisation": "per-window shoulder-midpoint-centre/shoulder-width-scale",
    "dominant_hand": "per-window mirrored-to-right-by-wrist-motion",
}
# Below this share of frames whose hands sit at their own pose wrist, a source labels hands
# from the image side and its store would teach the model swapped hands.
MIN_HAND_SIDE_AGREEMENT = 0.9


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
        np.memmap(root / "frames.f16", dtype=np.float16, mode="r", shape=(n, features.N_POINTS, 2))
        if n
        else np.zeros((0, features.N_POINTS, 2), np.float16)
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
        # A store is valid only once store.json is written last; an interrupted rebuild
        # must not leave new frames under the old metadata.
        (root / "store.json").unlink(missing_ok=True)
        self.fps = fps
        self._frames = open(root / "frames.f16.tmp", "wb")  # noqa: SIM115
        self._items: list[dict[str, Any]] = []
        self._offset = 0

    def add(self, feats: np.ndarray, item: dict[str, Any]) -> None:
        arr = np.ascontiguousarray(feats, dtype=np.float16)
        self._frames.write(arr.tobytes())
        self._items.append({**item, "offset": self._offset, "length": int(len(arr))})
        self._offset += len(arr)

    def abort(self) -> None:
        self._frames.close()
        (self.root / "frames.f16.tmp").unlink(missing_ok=True)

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


# ------------------------------------------------------------- corpus and dictionary


def _cache_raw(npz: Path) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Load one cache entry (only the face points used) and the image aspect of its unit."""
    meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
    video = meta.get("video") or {}
    w, h = video.get("width"), video.get("height")
    if not w or not h:
        raise DataFormatError(f"{npz.with_suffix('.json')}: no video width and height")
    x0, y0, x1, y1 = meta.get("crop") or (0.0, 0.0, 1.0, 1.0)
    aspect = (float(w) * (x1 - x0)) / (float(h) * (y1 - y0))
    with np.load(npz, allow_pickle=False) as z:
        t = z["t_ms"]
        face = z["face"]
        parts = {
            "pose": z["pose"][:, :, :2],
            "left_hand": z["left_hand"][:, :, :2],
            "right_hand": z["right_hand"][:, :, :2],
            "lips": face[:, features.LIP_POINTS, :2],
            "face_ratio": face[:, list(features.FACE_RATIO_POINTS), :2],
        }
    return t, parts, aspect


def _face_ratio_of(points4: np.ndarray, aspect: float) -> float | None:
    """Face shape ratio from the four ratio points (T, 4, 2), x scaled by the aspect."""
    full = np.full((len(points4), 468, 2), np.nan, np.float32)
    full[:, list(features.FACE_RATIO_POINTS)] = points4
    full[..., 0] *= aspect
    return features.face_shape_ratio(full)


def _check_hand_sides(agreement: list[float], what: str) -> float | None:
    if not agreement:
        return None
    mean = float(np.mean(agreement))
    if mean < MIN_HAND_SIDE_AGREEMENT:
        raise DataFormatError(
            f"{what}: hands sit at their own pose wrist in only {mean:.0%} of frames "
            f"(< {MIN_HAND_SIDE_AGREEMENT:.0%}); the source labels hands from the image side"
        )
    return round(mean, 4)


def _span_report(shares: list[float]) -> dict[str, Any]:
    return {
        "span_share_median": round(float(np.median(shares)), 4) if shares else None,
        "spans_nearly_whole_clip": sum(s > 0.9 for s in shares),
    }


def build_cache_store(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    out: Path,
    *,
    kind: str,
    fps: float,
    context_ms: int,
    backend_meta: dict[str, Any],
    manifest_sha256: str,
    categories: Iterable[str] = ("lexical",),
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Featurise manifest rows with a Signbank ID from the landmark cache.

    ``kind`` "corpus" takes corpus tokens of the given categories, cut with ``context_ms``
    of context; "dictionary" takes dictionary citation clips (no fold) whole: give
    ``context_ms`` 0 for them. Their span is the signing between the rests before and
    after it; a clip in which no sign is found counts as unusable. The report gives the
    median share of a clip that is span, and how many spans are nearly the whole clip
    (no rest was seen, so nothing was cut).
    """
    from ..data.manifest import CORPUS_SOURCES, DICTIONARY_SOURCES
    from ..landmarks.cache import row_entry_path

    if kind == "corpus":
        cats = set(categories)
        todo = [
            r
            for r in rows
            if r.get("source") in CORPUS_SOURCES and r.get("category") in cats and r.get("sign_id")
        ]
    elif kind == "dictionary":
        todo = [r for r in rows if r.get("source") in DICTIONARY_SOURCES and r.get("sign_id")]
    else:
        raise ValueError(f"unknown store kind {kind!r}")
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
    ratios: list[float] = []
    left_spans = 0
    span_shares: list[float] = []
    try:
        for k, (path, unit_rows) in enumerate(sorted(by_unit.items())):
            t_ms, parts, aspect = _cache_raw(path)
            end_of_unit = int(t_ms[-1]) + 1 if len(t_ms) else 0
            for r in sorted(unit_rows, key=lambda r: r["clip_id"]):
                start = int(r.get("start_ms") or 0)
                end = int(r["end_ms"]) if r.get("end_ms") is not None else end_of_unit
                lo = int(np.searchsorted(t_ms, start - context_ms, side="left"))
                hi = int(np.searchsorted(t_ms, end + context_ms, side="left"))
                raw = features.RawFrames(
                    t_ms=t_ms[lo:hi],
                    pose=parts["pose"][lo:hi],
                    face=parts["lips"][lo:hi],
                    left_hand=parts["left_hand"][lo:hi],
                    right_hand=parts["right_hand"][lo:hi],
                    face_is_lips=True,
                )
                feats = features.featurise(raw, fps, aspect)
                if feats is None:
                    skipped += 1
                    continue
                t0 = int(t_ms[lo])
                s0 = int(np.floor((start - t0) * fps / 1000.0 + 1e-9))
                s1 = int(np.ceil((end - t0) * fps / 1000.0 - 1e-9))
                s0, s1 = max(0, s0), min(len(feats), max(s1, s0 + 1))
                if kind == "dictionary":
                    signing = signing_span(feats, fps, aspect)
                    if signing is None:
                        skipped += 1
                        continue
                    s0, s1 = signing
                    span_shares.append((s1 - s0) / len(feats))
                view = (
                    features.normalise(feats[s0:s1], features.shoulder_frame(feats))
                    if s1 > s0
                    else None
                )
                if view is None:
                    skipped += 1
                    continue
                agr = features.hand_side_agreement(raw)
                if agr is not None:
                    agreement.append(agr)
                ratio = _face_ratio_of(parts["face_ratio"][lo:hi], aspect)
                if ratio is not None:
                    ratios.append(ratio)
                left_spans += int(features.left_dominant(view))
                w.add(
                    feats,
                    {
                        "clip_id": r["clip_id"],
                        "label": r["sign_id"],
                        "gloss": r.get("gloss"),
                        "signer_id": r.get("signer_id"),
                        "fold": r.get("fold") if kind == "corpus" else None,
                        "source": r["source"],
                        "licence": r.get("licence"),
                        "camera_view": r.get("camera_view"),
                        "hands": r.get("hands"),
                        "category": r.get("category"),
                        "span": [s0, s1],
                    },
                )
            if progress and (k + 1) % 10 == 0:
                progress(f"[{k + 1}/{len(by_unit)}] units featurised")
        hand_sides = _check_hand_sides(agreement, f"{kind} store {out}")
    except BaseException:
        w.abort()
        raise
    return w.close(
        {
            "source_kind": kind,
            "context_ms": context_ms,
            **({"span_rule": span_rule()} if kind == "dictionary" else {}),
            "inputs": {"manifest_sha256": manifest_sha256, "backend": backend_meta},
            "report": {
                "rows_selected": len(todo),
                "rows_without_landmarks": missing,
                "rows_unusable": skipped,
                "left_dominant_spans": left_spans,
                **(_span_report(span_shares) if kind == "dictionary" else {}),
                "hand_side_agreement_mean": hand_sides,
                "face_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
            },
        }
    )


def build_stream_store(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    out: Path,
    *,
    fps: float,
    margin_ms: int,
    backend_meta: dict[str, Any],
    manifest_sha256: str,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Whole corpus recordings as streams, for training and testing what finds signs in a
    stream (``tagger``): one item per signer and video, from ``margin_ms`` before the
    signer's first annotated token to as long after the last, with every token of the
    signer in it, lexical or not, as ``tokens``: [first frame, end frame, sign ID or None,
    category, hands]. Outside the tokens the signer is not signing as far as the corpus is
    annotated; the margin keeps to where annotation can be assumed.
    """
    from ..data.manifest import CORPUS_SOURCES
    from ..landmarks.cache import row_entry_path

    todo = [r for r in rows if r.get("source") in CORPUS_SOURCES and r.get("end_ms") is not None]
    by_unit: dict[Path, list[dict[str, Any]]] = {}
    missing = 0
    for r in todo:
        p = row_entry_path(cache_dir, r, backend_meta)
        if p is None or not p.is_file():
            missing += 1
            continue
        by_unit.setdefault(p, []).append(r)
    w = StoreWriter(out, fps)
    skipped = tokens_stored = 0
    try:
        units = sorted(by_unit.items(), key=lambda u: (str(u[1][0].get("signer_id")), u[0]))
        for k, (path, unit_rows) in enumerate(units):
            who = {(r.get("signer_id"), r.get("fold"), r["source"]) for r in unit_rows}
            if len(who) != 1:
                raise DataFormatError(f"{path}: tokens of more than one signer or fold")
            signer_id, fold, source = next(iter(who))
            t_ms, parts, aspect = _cache_raw(path)
            first = min(int(r.get("start_ms") or 0) for r in unit_rows)
            last = max(int(r["end_ms"]) for r in unit_rows)
            lo = int(np.searchsorted(t_ms, first - margin_ms, side="left"))
            hi = int(np.searchsorted(t_ms, last + margin_ms, side="left"))
            raw = features.RawFrames(
                t_ms=t_ms[lo:hi],
                pose=parts["pose"][lo:hi],
                face=parts["lips"][lo:hi],
                left_hand=parts["left_hand"][lo:hi],
                right_hand=parts["right_hand"][lo:hi],
                face_is_lips=True,
            )
            feats = features.featurise(raw, fps, aspect)
            if feats is None:
                skipped += len(unit_rows)
                continue
            t0 = int(t_ms[lo])
            tokens = []
            for r in unit_rows:
                s0 = int(np.floor((int(r.get("start_ms") or 0) - t0) * fps / 1000.0 + 1e-9))
                s1 = int(np.ceil((int(r["end_ms"]) - t0) * fps / 1000.0 - 1e-9))
                s0, s1 = max(0, s0), min(len(feats), max(s1, s0 + 1))
                if s1 > s0:
                    tokens.append([s0, s1, r.get("sign_id"), r.get("category"), r.get("hands")])
            tokens.sort(key=lambda t: (t[0], t[1], str(t[2])))
            tokens_stored += len(tokens)
            w.add(
                feats,
                {
                    "clip_id": f"stream:{path.stem}",
                    "signer_id": signer_id,
                    "fold": fold,
                    "source": source,
                    "licence": unit_rows[0].get("licence"),
                    "camera_view": unit_rows[0].get("camera_view"),
                    "tokens": tokens,
                },
            )
            if progress and (k + 1) % 10 == 0:
                progress(f"[{k + 1}/{len(by_unit)}] recordings featurised")
    except BaseException:
        w.abort()
        raise
    return w.close(
        {
            "source_kind": "stream",
            "margin_ms": margin_ms,
            "inputs": {"manifest_sha256": manifest_sha256, "backend": backend_meta},
            "report": {
                "rows_selected": len(todo),
                "rows_without_landmarks": missing,
                "rows_unusable": skipped,
                "tokens": tokens_stored,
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


def estimate_gislr_aspect(
    src: Path, reference_face_ratio: float, sample: int = 2000
) -> dict[str, Any]:
    """Width / height of the GISLR videos, which the files do not record.

    The face shape ratio (:func:`features.face_shape_ratio`) of the corpus, in units of image
    height, is a property of faces; on GISLR's raw coordinates it is that times the unknown
    width / height. The median over an evenly spaced sample of files gives the aspect.
    """
    s = _GislrSource(src)
    rows = list(s.rows())
    if not rows:
        raise DataFormatError(f"{src}: train.csv lists no sequences")
    step = max(1, len(rows) // sample)
    ratios = []
    for row in rows[::step][:sample]:
        frames, parts = gislr_frames(s.read(row["path"]))
        if len(frames):
            r = features.face_shape_ratio(parts["face"])
            if r is not None:
                ratios.append(r)
    if not ratios:
        raise DataFormatError(f"{src}: no face in the sampled files; give the aspect explicitly")
    raw = float(np.median(ratios))
    return {
        "aspect": round(raw / reference_face_ratio, 4),
        "method": "median raw face shape ratio / corpus face shape ratio",
        "raw_face_ratio_median": round(raw, 4),
        "reference_face_ratio": reference_face_ratio,
        "files_sampled": len(ratios),
    }


def build_gislr_store(
    src: Path,
    out: Path,
    *,
    fps: float,
    source_fps: float,
    aspect: dict[str, Any],
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Featurise the Google Isolated Sign Language Recognition training files.

    ``aspect`` is the image width / height of the videos under ``"aspect"``, with how it was
    found (:func:`estimate_gislr_aspect`, or given), recorded in the store.
    """
    s = _GislrSource(src)
    labels = json.loads(s.read("sign_to_prediction_index_map.json").decode("utf-8"))
    w = StoreWriter(out, fps)
    skipped = n = 0
    agreement: list[float] = []
    left_spans = 0
    try:
        for n, row in enumerate(s.rows(), 1):
            if limit is not None and n > limit:
                n -= 1
                break
            frames, parts = gislr_frames(s.read(row["path"]))
            if len(frames) == 0:
                skipped += 1
                continue
            t_ms = np.round((frames - frames[0]) * 1000.0 / source_fps).astype(np.int64)
            raw = features.RawFrames(
                t_ms=t_ms,
                pose=parts["pose"],
                face=parts["face"],
                left_hand=parts["left_hand"],
                right_hand=parts["right_hand"],
            )
            feats = features.featurise(raw, fps, float(aspect["aspect"]))
            if feats is None:
                skipped += 1
                continue
            agr = features.hand_side_agreement(raw)
            if agr is not None:
                agreement.append(agr)
            view = features.normalise(feats)
            left_spans += int(view is not None and features.left_dominant(view))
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
                },
            )
            if progress and n % 2000 == 0:
                progress(f"[{n}] GISLR sequences featurised")
        hand_sides = _check_hand_sides(agreement, f"GISLR store {out}")
    except BaseException:
        w.abort()
        raise
    return w.close(
        {
            "source_kind": "pretraining",
            "source_fps": source_fps,
            "aspect": aspect,
            "labels": sorted(f"gislr:{k}" for k in labels),
            "inputs": {
                "source": str(src),
                "source_sha256": sha256_file(src) if src.is_file() else None,
            },
            "report": {
                "rows_read": n,
                "rows_unusable": skipped,
                "left_dominant_spans": left_spans,
                "hand_side_agreement_mean": hand_sides,
            },
        }
    )
