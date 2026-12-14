"""The data audit on manifests written directly: which signs become candidates."""

import json
from pathlib import Path
from typing import Any

import pytest

from finsl.cli import main
from finsl.io_utils import sha256_file
from finsl.schemas_api import validation_errors

from .conftest import write_jsonl, write_video


@pytest.fixture
def video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "video" / "shared.avi", frames=100, size=(320, 240))


def _tokens(video: Path, gloss: str, tokens: int, signers: int, **fields: Any) -> list[dict]:
    """Manifest rows for ``tokens`` tokens of one sign, spread evenly over ``signers`` signers."""
    digest = sha256_file(video)
    rows = []
    for i in range(tokens):
        signer = i % signers
        row = {
            "clip_id": f"{fields.get('category', 'lexical')}-{gloss}-{i:04d}",
            "source": "cfinsl-p1",
            "source_version": "synthetic",
            "licence": "CC-BY-NC-SA-4.0",
            "signer_id": f"S{signer + 1:02d}",
            "fold": signer % 5,
            "sign_id": None,
            "gloss": gloss,
            "category": "lexical",
            "video_path": str(video),
            "video_sha256": digest,
            "start_ms": 40 * (i % 80),
            "end_ms": 40 * (i % 80) + 400,
            "camera_view": "signer",
            "hands": "right",
        }
        rows.append({**row, **fields})
    return rows


def _audit(tmp_path: Path, rows: list[dict], *args: str, name: str = "audit.json") -> dict:
    manifest = write_jsonl(tmp_path / "data" / "manifest.jsonl", rows)
    out = tmp_path / name
    assert main(["audit", "--manifest", str(manifest), "--out", str(out), *args]) == 0
    doc: dict = json.loads(out.read_text())
    return doc


def _candidates(doc: dict) -> list[str]:
    return [c["gloss"] for c in doc["candidates"]]


def test_candidates_need_20_tokens_from_5_signers(tmp_path: Path, video: Path) -> None:
    rows = (
        _tokens(video, "TALO", 20, 5)
        + _tokens(video, "KOIRA", 40, 4)  # too few signers
        + _tokens(video, "KISSA", 19, 5)  # too few tokens
        + _tokens(video, "AUTO", 25, 6)
    )
    doc = _audit(tmp_path, rows)
    assert validation_errors("finsl.audit/1", doc) == []
    assert _candidates(doc) == ["AUTO", "TALO"]  # ranked by token count
    assert doc["thresholds"] == {"min_tokens": 20, "min_signers": 5}


def test_thresholds_can_be_lowered(tmp_path: Path, video: Path) -> None:
    rows = _tokens(video, "TALO", 20, 5) + _tokens(video, "KOIRA", 12, 3)
    doc = _audit(tmp_path, rows, "--min-tokens", "10", "--min-signers", "3")
    assert _candidates(doc) == ["TALO", "KOIRA"]


def test_only_lexical_signs_are_candidates(tmp_path: Path, video: Path) -> None:
    rows = (
        _tokens(video, "TALO", 20, 5)
        + _tokens(video, "OS:minä", 30, 6, category="pointing")
        + _tokens(video, "t-a-l-o_sa", 25, 5, category="fingerspelling")
    )
    doc = _audit(tmp_path, rows)
    assert _candidates(doc) == ["TALO"]
    assert doc["fingerspelled_tokens"] == 25


def test_dictionary_clips_do_not_count_towards_the_thresholds(tmp_path: Path, video: Path) -> None:
    rows = _tokens(video, "TALO", 19, 5)
    for i in range(3):
        rows += _tokens(video, "TALO", 1, 1, source="signbank", fold=None)
        rows[-1].update(clip_id=f"signbank-TALO-{i}", signer_id=f"SB-{i}", sign_id="signbank:41")
    assert _candidates(_audit(tmp_path, rows)) == []


def test_audit_reports_frame_rate_and_resolution(tmp_path: Path, video: Path) -> None:
    doc = _audit(tmp_path, _tokens(video, "TALO", 20, 5))
    assert doc["video"]["fps"] == {"25": 1}
    assert doc["video"]["resolutions"] == {"320x240": 1}


def test_audit_is_repeatable(tmp_path: Path, video: Path) -> None:
    rows = _tokens(video, "TALO", 20, 5) + _tokens(video, "KOIRA", 30, 6)
    first, second = _audit(tmp_path, rows), _audit(tmp_path, rows, name="again.json")
    del first["generated_at"], second["generated_at"]
    assert first == second
