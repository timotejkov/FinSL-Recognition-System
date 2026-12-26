"""Leaving clips out of a feature store before training.

Two kinds of clip are left out of the released models' training material:

* corpus tokens that are one part of a compound. In CFinSL the annotator marks a compound
  with ``@y`` on the signer's notes tier (``ID_huomioita_<participant>``), over the stretch
  of its parts. A part is annotated with the ID-gloss of the plain sign, but it is often
  shortened or fused with its neighbour, so it is not an example of that sign made alone.
  A token counts as a part when such a note covers at least half of it. Tokens of a sign
  that is itself a compound with a Signbank entry of its own are kept: there the note
  marks the whole sign;
* dictionary videos that a signer judged to show another sign than their entry.

The new store shares ``frames.f16`` with its source: only ``items.jsonl`` and the item
count in ``store.json`` differ, so every remaining clip keeps its offset.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ..data.eaf import parse_eaf
from ..errors import DataFormatError
from ..io_utils import write_json
from .store import open_store

COMPOUND_CODE = "@y"
NOTES_TIER = "ID_huomioita_"
MIN_COVERED = 0.5
# cfinsl-p1:<session>/<file>:P<participant>:<start ms>-<end ms>:<hands>:<annotation id>
_CORPUS_CLIP = re.compile(r"cfinsl-p\d:([^/]+)/([^:]+):P(\d+):(\d+)-(\d+):[a-z]+:a\d+")
# signbank:<entry>:<path>_vid<video>[_<suffix>].mp4
_DICTIONARY_CLIP = re.compile(r"signbank:(\d+):.*_vid(\d+)(?:_[A-Za-z0-9]+)?\.mp4")

Span = tuple[int, int]


def compound_notes(eaf: Path) -> dict[str, list[Span]]:
    """Participant -> the stretches (ms) that a compound note covers in one ELAN file."""
    out: dict[str, list[Span]] = {}
    for tier in parse_eaf(eaf).tiers.values():
        if not tier.id.startswith(NOTES_TIER):
            continue
        spans: list[Span] = []
        for a in tier.annotations:
            if COMPOUND_CODE in a.value and a.start_ms is not None and a.end_ms is not None:
                spans.append((a.start_ms, a.end_ms))
        out[tier.id[len(NOTES_TIER) :]] = spans
    return out


def under_note(start_ms: int, end_ms: int, notes: Iterable[Span]) -> bool:
    """Whether one note covers at least half of the token."""
    need = MIN_COVERED * (end_ms - start_ms)
    return any(min(b, end_ms) - max(a, start_ms) >= need for a, b in notes)


def corpus_compound_parts(
    items: list[dict[str, Any]],
    notes_of: Callable[[str, str], dict[str, list[Span]]],
    compound_entries: set[str],
) -> list[bool]:
    """For every corpus item, whether it is a marked part of a compound.

    ``notes_of(session, file)`` returns :func:`compound_notes` of that recording;
    ``compound_entries`` are the labels (``signbank:<id>``) of signs that are compounds
    themselves.
    """
    out = []
    for it in items:
        m = _CORPUS_CLIP.fullmatch(it["clip_id"])
        if not m:
            raise DataFormatError(f"not a CFinSL token: {it['clip_id']}")
        session, file, participant, start, end = m.groups()
        marked = under_note(int(start), int(end), notes_of(session, file).get(participant, []))
        out.append(marked and it["label"] not in compound_entries)
    return out


def dictionary_video(clip_id: str) -> tuple[int, int]:
    """(Signbank entry, video number) of a dictionary clip."""
    m = _DICTIONARY_CLIP.fullmatch(clip_id)
    if not m:
        raise DataFormatError(f"not a Signbank video: {clip_id}")
    return int(m.group(1)), int(m.group(2))


def write_subset(source: Path, out: Path, keep: list[bool], note: str) -> dict[str, Any]:
    """Write the store at ``source`` without the items whose ``keep`` is false."""
    store = open_store(source)
    if len(keep) != len(store.items):
        raise DataFormatError(f"{source}: {len(store.items)} items, {len(keep)} decisions")
    if out.resolve() == source.resolve():
        raise DataFormatError("the new store must not replace its source")
    items = [it for it, k in zip(store.items, keep, strict=True) if k]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    frames = out / "frames.f16"
    if frames.exists():
        frames.unlink()
    try:
        os.link(source / "frames.f16", frames)
    except OSError:  # another file system
        shutil.copy2(source / "frames.f16", frames)
    meta = dict(store.meta)
    meta["items"] = len(items)
    meta["subset"] = {"of_items": len(store.items), "left_out": len(store.items) - len(items)}
    meta["subset"]["note"] = note
    write_json(out / "store.json", meta)
    return meta["subset"]
