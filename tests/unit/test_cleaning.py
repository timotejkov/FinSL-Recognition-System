"""Leaving compound parts and listed dictionary videos out of a store."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl.errors import DataFormatError
from finsl.model import cleaning, features
from finsl.model.store import StoreWriter, open_store

from .conftest import write_eaf

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "clean-training-stores.py"


def _store(root: Path, items: list[dict[str, Any]]) -> Path:
    w = StoreWriter(root, 25.0)
    for n, it in enumerate(items):
        w.add(np.full((3, features.N_POINTS, 2), float(n), np.float32), it)
    w.close({})
    return root


def _token(start: int, end: int, label: str, participant: int = 1) -> dict[str, Any]:
    clip = f"cfinsl-p1:S1/S1:P{participant}:{start}-{end}:both:a{start}"
    return {"clip_id": clip, "label": label, "gloss": label.upper()}


def test_compound_notes_reads_only_compound_codes(tmp_path: Path) -> None:
    eaf = write_eaf(
        tmp_path / "S1.eaf",
        [
            ("ID_huomioita_1", 100, 300, "@y", None, None),
            ("ID_huomioita_1", 500, 600, "epäselvä", None, None),
            ("ID_huomioita_2", 0, 50, "@y ja @neg", None, None),
            ("ID_1_oik", 100, 200, "LUMI", None, None),
        ],
    )
    assert cleaning.compound_notes(eaf) == {"1": [(100, 300)], "2": [(0, 50)]}


def test_under_note_needs_half_of_the_token() -> None:
    assert cleaning.under_note(100, 200, [(150, 400)])
    assert not cleaning.under_note(100, 200, [(151, 400)])
    assert not cleaning.under_note(100, 200, [])


def test_parts_respect_participant_and_compound_entries() -> None:
    notes = {"1": [(100, 300)]}
    items = [
        _token(100, 200, "signbank:1"),  # part
        _token(100, 200, "signbank:1", participant=2),  # the other signer has no note
        _token(100, 300, "signbank:73"),  # the compound sign itself
        _token(400, 500, "signbank:1"),  # outside the note
    ]
    part = cleaning.corpus_compound_parts(items, lambda s, f: notes, {"signbank:73"})
    assert part == [True, False, False, False]
    with pytest.raises(DataFormatError):
        cleaning.corpus_compound_parts([{"clip_id": "x", "label": "y"}], lambda s, f: notes, set())


def test_dictionary_video_ids() -> None:
    assert cleaning.dictionary_video("signbank:143:videos/AI/AINA-143_vid925_iOVIA3w.mp4") == (
        143,
        925,
    )
    assert cleaning.dictionary_video("signbank:2965:videos/PE/PEST%C3%84-2965_vid1509.mp4") == (
        2965,
        1509,
    )
    with pytest.raises(DataFormatError):
        cleaning.dictionary_video("suvi:12:clip.mp4")


def test_write_subset_keeps_offsets_and_frames(tmp_path: Path) -> None:
    src = _store(tmp_path / "src", [_token(n * 100, n * 100 + 50, "signbank:1") for n in range(4)])
    info = cleaning.write_subset(src, tmp_path / "out", [True, False, True, True], "test")
    assert info["left_out"] == 1 and info["of_items"] == 4
    before, after = open_store(src), open_store(tmp_path / "out")
    assert [it["clip_id"] for it in after.items] == [
        it["clip_id"] for i, it in enumerate(before.items) if i != 1
    ]
    assert float(after.clip(1)[0, 0, 0]) == 2.0  # third source clip, frames untouched
    assert len(open_store(src).items) == 4
    with pytest.raises(DataFormatError):
        cleaning.write_subset(src, src, [True] * 4, "test")
    with pytest.raises(DataFormatError):
        cleaning.write_subset(src, tmp_path / "bad", [True], "test")


def test_script_writes_both_stores_and_a_report(tmp_path: Path) -> None:
    write_eaf(tmp_path / "sessions/S1/S1.eaf", [("ID_huomioita_1", 0, 100, "@y", None, None)])
    _store(
        tmp_path / "corpus",
        [
            _token(0, 100, "signbank:1"),
            _token(0, 100, "signbank:73"),
            _token(200, 300, "signbank:1"),
        ],
    )
    _store(
        tmp_path / "dict",
        [
            {"clip_id": "signbank:57:videos/KA/KATSOA-57_vid2092.mp4", "label": "signbank:57"},
            {"clip_id": "signbank:57:videos/KA/KATSOA-57_vid1.mp4", "label": "signbank:57"},
        ],
    )
    material = tmp_path / "material.json"
    material.write_text(
        json.dumps(
            {
                "dictionary_videos_left_out": {"videos": [{"entry": 57, "video": 2092}]},
                "compound_entries": {"entries": [73]},
            }
        )
    )
    args = [sys.executable, str(SCRIPT), "--corpus-store", str(tmp_path / "corpus")]
    args += ["--dictionary-store", str(tmp_path / "dict"), "--sessions", str(tmp_path / "sessions")]
    args += ["--material", str(material), "--out", str(tmp_path / "clean")]
    subprocess.run(args, check=True, capture_output=True)
    report = json.loads((tmp_path / "clean/report.json").read_text())
    assert report["compound_parts_left_out"] == 1 and report["corpus_tokens_kept"] == 2
    assert report["dictionary_videos_left_out"] == 1 and report["dictionary_signs_kept"] == 1
    assert len(open_store(tmp_path / "clean/store-corpus").items) == 2
    assert len(open_store(tmp_path / "clean/store-dictionary").items) == 1

    material.write_text(
        json.dumps(
            {
                "dictionary_videos_left_out": {"videos": [{"entry": 9, "video": 9}]},
                "compound_entries": {"entries": []},
            }
        )
    )
    assert subprocess.run(args, capture_output=True).returncode == 1


def test_shipped_material_file_is_well_formed() -> None:
    material = json.loads((SCRIPT.parents[1] / "configs/training-material.json").read_text())
    assert len(material["dictionary_videos_left_out"]["videos"]) == 8
    assert all(isinstance(i, int) for i in material["compound_entries"]["entries"])
