"""Manifest of labelled clips and its merge rules.

``manifest.jsonl`` holds one JSON object per line, sorted by ``clip_id`` and serialised
with sorted keys, so that the same inputs always give a byte-identical file. Each importer
replaces all rows of its own source and leaves the others untouched.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..errors import DataFormatError
from ..io_utils import iter_jsonl, write_jsonl
from ..schemas_api import validation_errors

SCHEMA = "finsl.manifest/1"
CORPUS_SOURCES = frozenset({"cfinsl-p1", "cfinsl-p2"})
DICTIONARY_SOURCES = frozenset({"signbank", "suvi", "spot", "signwiki", "aslcitizen", "slovo", "ytsl25"})

MANIFEST_NAME = "manifest.jsonl"
FOLDS_NAME = "folds.json"


def read_manifest(path: str | Path, validate: bool = True) -> list[dict[str, Any]]:
    rows = list(iter_jsonl(path))
    if validate:
        validate_rows(rows, where=str(path))
    return rows


def validate_rows(rows: Iterable[dict[str, Any]], where: str = "manifest") -> None:
    seen: set[str] = set()
    problems: list[str] = []
    for n, row in enumerate(rows, 1):
        for err in validation_errors(SCHEMA, row):
            problems.append(f"row {n}: {err}")
        cid = row.get("clip_id")
        if isinstance(cid, str):
            if cid in seen:
                problems.append(f"row {n}: duplicate clip_id {cid!r}")
            seen.add(cid)
        start, end = row.get("start_ms"), row.get("end_ms")
        if isinstance(start, int) and isinstance(end, int) and end <= start:
            problems.append(f"row {n}: end_ms {end} is not after start_ms {start}")
        if row.get("source") in DICTIONARY_SOURCES and row.get("fold") is not None:
            problems.append(f"row {n}: dictionary clips are training-only and must have fold null")
        if len(problems) >= 20:
            break
    if problems:
        raise DataFormatError(f"{where}: invalid manifest: " + "; ".join(problems))


def merge_source(
    existing: list[dict[str, Any]], new_rows: list[dict[str, Any]], sources: set[str]
) -> list[dict[str, Any]]:
    """Replace every row whose source is in ``sources`` with ``new_rows``.

    A clip_id must be unique: a duplicate within the new rows, or a clash with a row of
    another source, is an error rather than a silent overwrite.
    """
    kept = [r for r in existing if r.get("source") not in sources]
    merged = {r["clip_id"]: r for r in kept}
    seen: set[str] = set()
    for r in new_rows:
        cid = r["clip_id"]
        if cid in seen:
            raise DataFormatError(f"duplicate clip_id {cid!r} in the imported rows")
        if cid in merged:
            raise DataFormatError(
                f"clip_id {cid!r} of source {r.get('source')!r} clashes with a row of source "
                f"{merged[cid].get('source')!r}"
            )
        seen.add(cid)
        merged[cid] = r
    return [merged[k] for k in sorted(merged)]


def write_manifest(path: str | Path, rows: list[dict[str, Any]]) -> None:
    rows = sorted(rows, key=lambda r: r["clip_id"])
    validate_rows(rows, where=str(path))
    write_jsonl(path, rows)


SOURCES_NAME = "sources.json"


def read_sources(root: Path) -> dict[str, Any]:
    """Return ``{source: {"video_root": path, ...}}`` recorded by the importers."""
    from ..io_utils import read_json

    p = root / SOURCES_NAME
    if not p.is_file():
        return {}
    doc = read_json(p)
    return dict(doc.get("sources", {})) if isinstance(doc, dict) else {}


def record_source(root: Path, source: str, info: dict[str, Any]) -> None:
    """Remember where a source's videos live, so video_path can stay relative and portable."""
    from ..io_utils import write_json

    sources = read_sources(root)
    sources[source] = info
    write_json(
        root / SOURCES_NAME, {"schema": "finsl.sources/1", "sources": dict(sorted(sources.items()))}
    )
