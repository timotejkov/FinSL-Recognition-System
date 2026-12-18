"""Dictionary importer for Suomen Signbank and other dictionaries (Suvi, S-pot).

Suomen Signbank publishes no bulk export, so the importer reads a dictionary export in
JSON Lines, one entry per line, as defined by ``finsl.dictionary-entry/1``. Data from any
source is converted to that format first. Video files are referenced by a path relative
to the export file.

Outputs: manifest rows (one per citation clip, training only, fold null) and
``signbank_index.json`` (gloss ID -> gloss and Finnish, Swedish and English equivalents),
which the CFinSL importer uses to resolve glosses and from which a recogniser's results
can name those equivalents.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

from ..errors import ConfigError, DataFormatError, FinslError, InputMissingError
from ..io_utils import iter_jsonl, sha256_file, utc_now
from .manifest import DICTIONARY_SOURCES
from ..schemas_api import validation_errors

INDEX_NAME = "signbank_index.json"
INDEX_SCHEMA = "finsl.signbank-index/1"


# Column names of the FinSL-signbank gloss CSV export, mapped to dictionary-entry fields.
CSV_COLUMNS = {
    "id": ("Signbank ID", "id", "ID"),
    "gloss": ("Annotation ID Gloss", "Gloss", "gloss", "idgloss"),
    "fi": ("Finnish", "Translations (fin)", "fi"),
    "sv": ("Swedish", "Translations (swe)", "sv"),
    "en": ("English", "Translations (eng)", "en"),
    "language": ("Language", "language"),
    "lexicon": ("Dataset", "Lexicon", "lexicon"),
    "video": ("Video", "Videos", "video"),
}


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").replace(";", ",").split(",") if v.strip()]


def read_csv_export(path: Path) -> Iterator[dict[str, Any]]:
    """Convert a Signbank gloss CSV export to ``finsl.dictionary-entry/1`` entries."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []

        def col(field: str) -> str | None:
            return next((c for c in CSV_COLUMNS[field] if c in cols), None)

        c_id, c_gloss = col("id"), col("gloss")
        if not c_id or not c_gloss:
            raise DataFormatError(f"{path}: needs an ID column and a gloss column; found {cols}")
        for row in reader:
            entry: dict[str, Any] = {"gloss": (row.get(c_gloss) or "").strip()}
            raw_id = (row.get(c_id) or "").strip()
            entry["id"] = int(raw_id) if raw_id.isdigit() else raw_id
            for field in ("fi", "sv", "en"):
                c = col(field)
                if c:
                    entry[field] = _split(row.get(c))
            for field in ("language", "lexicon"):
                c = col(field)
                if c and row.get(c):
                    entry[field] = row[c].strip()
            c = col("video")
            videos = []
            for v in _split(row.get(c) if c else None):
                videos.append({"url": v} if v.startswith(("http://", "https://")) else {"path": v})
            entry["videos"] = videos
            yield entry


def iter_export(source: Path) -> tuple[Path, Iterator[dict[str, Any]]]:
    """Open a dictionary export: a .jsonl or .csv file, or a directory holding one."""
    if source.is_dir():
        found = sorted(source.glob("*.jsonl")) + sorted(source.glob("*.csv"))
        if len(found) != 1:
            raise InputMissingError(
                f"{source}: expected exactly one .jsonl or .csv export, found {[p.name for p in found]}"
            )
        source = found[0]
    if not source.is_file():
        raise InputMissingError(f"dictionary export not found: {source}")
    if source.suffix.lower() == ".csv":
        return source, read_csv_export(source)
    return source, iter_jsonl(source)


def _duration_ms(path: Path) -> int | None:
    """Clip length from the video header, or None when it cannot be read."""
    try:
        from ..landmarks.video import probe

        info = probe(path)
    except FinslError:
        return None
    if info.fps <= 0 or info.n_frames <= 0:
        return None
    return int(round(info.n_frames * 1000.0 / info.fps))


def _safe_relative(path: str | None) -> str | None:
    """A video path from the export as a POSIX path inside the export folder, or None.

    Absolute paths, drive letters and ``..`` segments are refused, so an export cannot make
    the importer hash or later read files outside its own folder.
    """
    if not path:
        return None
    text = path.replace("\\", "/")
    pure = PurePosixPath(text)
    if pure.is_absolute() or ":" in pure.parts[0] or any(p == ".." for p in pure.parts):
        return None
    parts = [p for p in pure.parts if p not in ("", ".")]
    return "/".join(parts) or None


class DictionaryImporter:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        if cfg["source"] not in DICTIONARY_SOURCES:
            raise ConfigError(
                f"dictionary source must be one of {sorted(DICTIONARY_SOURCES)}, not {cfg['source']!r}"
            )
        self.source = cfg["source"]
        self.languages = set(cfg.get("languages") or [])

    def run(self, export: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        export, entries_iter = iter_export(export)
        base = export.parent
        rows: list[dict[str, Any]] = []
        entries: dict[str, Any] = {}
        report: dict[str, Any] = {
            "schema": "finsl.import-report/1",
            "started_at": utc_now(),
            "source": self.source,
            "source_version": self.cfg["source_version"],
            "licence": self.cfg["licence"],
            "entries": 0,
            "entries_skipped_language": 0,
            "entries_invalid": [],
            "clips": 0,
            "clips_without_local_video": 0,
            "clips_duplicate": 0,
        }
        for n, entry in enumerate(entries_iter, 1):
            errs = validation_errors("finsl.dictionary-entry/1", entry)
            if errs:
                report["entries_invalid"].append({"line": n, "errors": errs[:3]})
                continue
            lang = entry.get("language")
            if self.languages and lang is not None and lang not in self.languages:
                report["entries_skipped_language"] += 1
                continue
            report["entries"] += 1
            gid = int(entry["id"])
            entries[str(gid)] = {
                "gloss": entry["gloss"],
                "lexicon": entry.get("lexicon"),
                "language": lang,
                "fi": entry.get("fi", []),
                "sv": entry.get("sv", []),
                "en": entry.get("en", []),
                "url": entry.get("url"),
            }
            seen: set[str] = set()
            for k, video in enumerate(entry.get("videos", [])):
                rel = _safe_relative(video.get("path"))
                if video.get("path") and rel is None:
                    report["entries_invalid"].append(
                        {"line": n, "errors": [f"unsafe video path {video['path']!r}"]}
                    )
                    continue
                local = base / rel if rel else None
                present = local is not None and local.is_file()
                ref = rel or video.get("url") or f"video{k}"
                if ref in seen:
                    report["clips_duplicate"] += 1
                    continue
                seen.add(ref)
                if not present:
                    report["clips_without_local_video"] += 1
                row: dict[str, Any] = {
                    "schema": "finsl.manifest/1",
                    "clip_id": f"{self.source}:{gid}:{ref}",
                    "source": self.source,
                    "source_version": str(self.cfg["source_version"]),
                    "licence": self.cfg["licence"],
                    "signer_id": entry.get("signer_id"),
                    "fold": None,
                    # Foreign or community sources keep their own ID space unless the export
                    # maps the entry to a Signbank gloss (sign_id).
                    "sign_id": entry.get("sign_id")
                    or (f"signbank:{gid}" if self.source in ("signbank", "suvi", "spot") else f"{self.source}:{gid}"),
                    "gloss": entry["gloss"],
                    "category": "lexical",
                    "video_path": rel if present else None,
                    "video_sha256": sha256_file(local) if present and local else None,
                    "start_ms": int(video.get("start_ms", 0)),
                    "end_ms": video.get("end_ms")
                    if video.get("end_ms") is not None
                    else (_duration_ms(local) if present and local else None),
                    "camera_view": "citation",
                    "hands": "unknown",
                    "crop": None,
                }
                if entry.get("url"):
                    row["signbank_url"] = entry["url"]
                rows.append(row)
        report["clips"] = len(rows)
        index = {
            "schema": INDEX_SCHEMA,
            "source": self.source,
            "entries": dict(sorted(entries.items(), key=lambda kv: int(kv[0]))),
        }
        return rows, report, index
