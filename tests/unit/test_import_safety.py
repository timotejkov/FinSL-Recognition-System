"""What the importers and the video resolver refuse: duplicate clip IDs and paths that
leave their folder."""

import json
from pathlib import Path

import pytest

from finsl.cli import main
from finsl.data.manifest import merge_source, read_manifest
from finsl.errors import DataFormatError

from .conftest import write_video


def test_merge_rejects_duplicate_clip_ids() -> None:
    row = {"clip_id": "x", "source": "cfinsl-p1"}
    with pytest.raises(DataFormatError):
        merge_source([], [row, dict(row)], {"cfinsl-p1"})
    with pytest.raises(DataFormatError):
        merge_source([{"clip_id": "x", "source": "signbank"}], [row], {"cfinsl-p1"})
    assert merge_source([row], [row], {"cfinsl-p1"}) == [row]  # re-import replaces


def _signbank(tmp_path: Path, videos: str) -> tuple[int, Path]:
    src = tmp_path / "sb"
    src.mkdir(exist_ok=True)
    (src / "export.csv").write_text(
        f'Signbank ID,Annotation ID Gloss,Finnish,Video\n1,TALO,talo,"{videos}"\n',
        encoding="utf-8",
    )
    out = tmp_path / "root"
    rc = main(["import", "signbank", "--source", str(src), "--out", str(out)])
    return rc, out


def test_signbank_same_basename_in_two_folders(tmp_path: Path) -> None:
    for d in ("a", "b"):
        write_video(tmp_path / "sb" / d / "talo.mp4", frames=5)
    rc, out = _signbank(tmp_path, "a/talo.mp4;b/talo.mp4")
    assert rc == 0
    rows = read_manifest(out / "manifest.jsonl")
    assert sorted(r["video_path"] for r in rows) == ["a/talo.mp4", "b/talo.mp4"]
    assert len({r["clip_id"] for r in rows}) == 2


@pytest.mark.parametrize("bad", ["../secret.mp4", "/etc/passwd", "C:/x.mp4", "a/../../x.mp4"])
def test_signbank_rejects_unsafe_video_paths(tmp_path: Path, bad: str) -> None:
    rc, out = _signbank(tmp_path, bad)
    assert rc == 0
    report = json.loads((out / "import_report_signbank.json").read_text())
    assert read_manifest(out / "manifest.jsonl") == []
    assert "unsafe video path" in json.dumps(report["entries_invalid"])


def test_video_resolver_refuses_paths_outside_the_root(tmp_path: Path) -> None:
    from finsl.cli import _video_resolver

    (tmp_path / "sources.json").write_text(
        json.dumps({"schema": "finsl.sources/1", "sources": {"signbank": {"video_root": "v"}}})
    )
    resolve = _video_resolver(tmp_path / "manifest.jsonl", [])
    with pytest.raises(DataFormatError):
        resolve({"source": "signbank", "clip_id": "c", "video_path": "../../etc/passwd"})
