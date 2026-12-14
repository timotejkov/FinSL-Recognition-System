import json
from pathlib import Path

import pytest

from finsl.cli import main
from finsl.data.manifest import read_manifest
from finsl.io_utils import sha256_file

from .conftest import PRIVACY, write_eaf, write_jsonl, write_video


def _import(c: dict[str, Path], *extra: str) -> int:
    return main(
        [
            "import",
            "cfinsl",
            "--eaf",
            str(c["eaf"]),
            "--video",
            str(c["video"]),
            "--out",
            str(c["root"]),
            "--privacy-notice",
            PRIVACY,
            "--source-version",
            "1.0",
            *extra,
        ]
    )


def test_privacy_notice_is_recorded_not_required(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["import", "cfinsl", "--eaf", str(corpus["eaf"]), "--out", str(corpus["root"])])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["privacy_notice_url"] is None


def test_cfinsl_rows(corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert _import(corpus) == 0
    report = json.loads(capsys.readouterr().out)
    rows = read_manifest(corpus["root"] / "manifest.jsonl")
    by = {(r["eaf_path"], r["signer_id"], r["start_ms"]): r for r in rows}

    talo = by[("CFINSL2014_011_01.eaf", "cfinsl-2014_011_1", 1000)]
    assert talo["hands"] == "both" and talo["end_ms"] == 1500
    assert talo["sign_id"] == "signbank:41" and talo["category"] == "lexical"
    assert talo["camera_view"] == "joint" and talo["crop"] == [0.0, 0.0, 0.5, 1.0]
    assert talo["licence"] == "CC-BY-NC-SA-4.0" and talo["source"] == "cfinsl-p1"
    assert talo["video_path"] == "CFINSL2014_011_01.mp4" and len(talo["video_sha256"]) == 64

    koira = by[("CFINSL2014_011_01.eaf", "cfinsl-2014_011_2", 1000)]
    assert koira["gloss"] == "KOIRA" and koira["codes"] == ["@neg"] and koira["hands"] == "left"
    assert koira["crop"] == [0.5, 0.0, 1.0, 1.0]

    cats = {r["raw_gloss"]: r["category"] for r in rows}
    assert cats["OS:minä"] == "pointing"
    assert cats["p-e-k-k-a_sa"] == "fingerspelling"
    assert cats["KISSA"] == "other"
    assert cats["PALM-UP_ele"] == "gesture"

    assert report["tokens"] == report["tokens_in_manifest"] == len(rows) == 8
    assert report["tokens_without_video"] == {}
    assert report["two_handed_merged"] == 1
    assert report["tiers_unmatched"] == {"Käännös_1": 1}
    assert report["sign_id_resolved"] == {
        "cve_ref": 1,
        "gloss_lookup": 0,
        "corpus_gloss": 1,
        "unresolved": 2,
    }

    # One signer's tokens are all in one fold, and the two partners of a pair, recorded in
    # the same annotation file, share it.
    doc = json.loads((corpus["root"] / "folds.json").read_text())
    folds = doc["signers"]
    assert set(folds) == {"cfinsl-2014_011_1", "cfinsl-2014_011_2"}
    for r in rows:
        assert r["fold"] == folds[r["signer_id"]]
    assert len(set(folds.values())) == 1
    assert doc["schema"] == "finsl.folds/2"
    assert doc["groups"] == [["cfinsl-2014_011_1", "cfinsl-2014_011_2"]]


def test_rerun_is_byte_identical(corpus: dict[str, Path]) -> None:
    assert _import(corpus) == 0
    first = (corpus["root"] / "manifest.jsonl").read_bytes()
    folds = (corpus["root"] / "folds.json").read_bytes()
    assert _import(corpus) == 0
    assert (corpus["root"] / "manifest.jsonl").read_bytes() == first
    assert (corpus["root"] / "folds.json").read_bytes() == folds


def test_existing_folds_are_kept(corpus: dict[str, Path]) -> None:
    corpus["root"].mkdir(parents=True)
    (corpus["root"] / "folds.json").write_text(
        json.dumps(
            {"schema": "finsl.folds/1", "signers": {"cfinsl-2014_011_1": 3, "cfinsl-2014_011_2": 3}}
        )
    )
    assert _import(corpus) == 0
    folds = json.loads((corpus["root"] / "folds.json").read_text())["signers"]
    assert folds == {"cfinsl-2014_011_1": 3, "cfinsl-2014_011_2": 3}


def test_tokens_without_video_are_reported_not_in_manifest(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (corpus["video"] / "CFINSL2014_011_02.mp4").unlink()
    assert _import(corpus) == 0
    report = json.loads(capsys.readouterr().out)
    rows = read_manifest(corpus["root"] / "manifest.jsonl")
    assert not [r for r in rows if r["eaf_path"] == "CFINSL2014_011_02.eaf"]
    assert report["missing_videos"] == ["CFINSL2014_011_02.mp4"]
    assert report["tokens_without_video"] == {"lexical": 2}
    assert report["tokens"] == 8 and report["tokens_in_manifest"] == 6


def _add_second_view(corpus: dict[str, Path], name: str = "CFINSL2014_011_01_B.mp4") -> None:
    """Add a second camera file and list it in the EAF, as ELAN does for multi-view files."""
    (corpus["video"] / name).write_bytes(b"x")
    eaf = corpus["eaf"] / "CFINSL2014_011_01.eaf"
    xml = eaf.read_text(encoding="utf-8")
    extra = (
        f'<MEDIA_DESCRIPTOR MEDIA_URL="file:///corpus/{name}" '
        f'RELATIVE_MEDIA_URL="./{name}" MIME_TYPE="video/mp4"/>'
    )
    eaf.write_text(xml.replace("</HEADER>", extra + "</HEADER>"), encoding="utf-8")


def test_ambiguous_camera_view_is_reported(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _add_second_view(corpus)
    assert _import(corpus) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["video"]["ambiguous"] > 0
    assert {u["eaf"] for u in report["unresolved_video"]} == {"CFINSL2014_011_01.eaf"}


def test_camera_view_rules(corpus: dict[str, Path], tmp_path: Path) -> None:
    _add_second_view(corpus)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "cfinsl:\n  camera_views:\n"
        "    - {pattern: '_01\\.mp4$', participant: 1, view: front-1, crop: null}\n"
        "    - {pattern: '_B\\.mp4$', participant: 2, view: front-2, crop: null}\n"
    )
    rc = main(
        [
            "--config",
            str(cfg),
            "import",
            "cfinsl",
            "--eaf",
            str(corpus["eaf"]),
            "--video",
            str(corpus["video"]),
            "--out",
            str(corpus["root"]),
            "--privacy-notice",
            PRIVACY,
        ]
    )
    assert rc == 0
    rows = [
        r
        for r in read_manifest(corpus["root"] / "manifest.jsonl")
        if r["eaf_path"].endswith("_01.eaf")
    ]
    views = {(r["signer_id"], r["camera_view"], r["video_path"]) for r in rows}
    assert ("cfinsl-2014_011_1", "front-1", "CFINSL2014_011_01.mp4") in views
    assert ("cfinsl-2014_011_2", "front-2", "CFINSL2014_011_01_B.mp4") in views


def test_unknown_config_key_is_usage_error(corpus: dict[str, Path], tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("cfinsl:\n  nonsense: 1\n")
    assert main(["--config", str(cfg), "schema"]) == 2


def test_signbank_then_cfinsl_resolves_by_gloss(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    export_dir = corpus["tmp"] / "signbank"
    (export_dir / "media").mkdir(parents=True)
    (export_dir / "media" / "KOIRA-77.mp4").write_bytes(b"video")
    write_jsonl(
        export_dir / "export.jsonl",
        [
            {
                "id": 77,
                "gloss": "KOIRA",
                "language": "fse",
                "fi": ["koira"],
                "sv": ["hund"],
                "videos": [{"path": "media/KOIRA-77.mp4"}],
                "url": "https://signbank.csc.fi/dictionary/gloss/77",
            },
            {
                "id": 78,
                "gloss": "HUND",
                "language": "fss",
                "videos": [{"url": "https://x/HUND.mp4"}],
            },
            {
                "id": 79,
                "gloss": "KISSA",
                "language": "fse",
                "videos": [{"url": "https://x/KISSA.mp4"}],
            },
            {"gloss": "INVALID"},
        ],
    )
    rc = main(
        [
            "import",
            "signbank",
            "--source",
            str(export_dir / "export.jsonl"),
            "--out",
            str(corpus["root"]),
            "--source-version",
            "2026-12",
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert (
        rep["entries"] == 2
        and rep["entries_skipped_language"] == 1
        and len(rep["entries_invalid"]) == 1
    )
    assert rep["clips_without_local_video"] == 1
    assert _import(corpus) == 0
    rows = read_manifest(corpus["root"] / "manifest.jsonl")
    dict_rows = [r for r in rows if r["source"] == "signbank"]
    assert {r["sign_id"] for r in dict_rows} == {"signbank:77", "signbank:79"}
    assert all(r["fold"] is None for r in dict_rows)
    koira = [r for r in rows if r["source"] == "cfinsl-p1" and r["gloss"] == "KOIRA"]
    assert koira and all(r["sign_id"] == "signbank:77" for r in koira)
    sources = json.loads((corpus["root"] / "sources.json").read_text())["sources"]
    assert set(sources) == {"cfinsl-p1", "signbank"}


def test_existing_folds_that_split_a_pair_are_refused(corpus: dict[str, Path]) -> None:
    corpus["root"].mkdir(parents=True)
    (corpus["root"] / "folds.json").write_text(
        json.dumps(
            {"schema": "finsl.folds/1", "signers": {"cfinsl-2014_011_1": 3, "cfinsl-2014_011_2": 1}}
        )
    )
    assert _import(corpus) == 2  # data format error: reassign the folds
    assert _import(corpus, "--reassign-folds") == 0
    folds = json.loads((corpus["root"] / "folds.json").read_text())["signers"]
    assert len(set(folds.values())) == 1


def test_folds_assign_regroups_and_keeps_links(corpus: dict[str, Path]) -> None:
    from finsl.cli import main

    assert _import(corpus) == 0
    root = corpus["root"]
    assert main(["folds", "assign", "--root", str(root)]) == 0
    assert main(["folds", "assign", "--root", str(root), "--link", "cfinsl-2014_011_1"]) == 2
    assert main(["folds", "assign", "--root", str(root), "--link", "x,cfinsl-2014_011_1"]) == 2
    assert (
        main(
            [
                "folds",
                "assign",
                "--root",
                str(root),
                "--link",
                "cfinsl-2014_011_1,cfinsl-2014_011_2",
            ]
        )
        == 0
    )
    doc = json.loads((root / "folds.json").read_text())
    assert doc["links"] == [["cfinsl-2014_011_1", "cfinsl-2014_011_2"]]
    # A re-import and a plain reassignment keep the links; --clear-links drops them.
    assert _import(corpus) == 0
    assert json.loads((root / "folds.json").read_text())["links"] == doc["links"]
    assert main(["folds", "assign", "--root", str(root)]) == 0
    assert json.loads((root / "folds.json").read_text())["links"] == doc["links"]
    assert main(["folds", "assign", "--root", str(root), "--clear-links"]) == 0
    assert json.loads((root / "folds.json").read_text())["links"] == []


def test_different_signs_on_the_two_hands_stay_separate(tmp_path: Path) -> None:
    c = {"eaf": tmp_path / "eaf", "video": tmp_path / "video", "root": tmp_path / "data"}
    write_eaf(
        c["eaf"] / "CFINSL2014_011_01.eaf",
        [
            ("ID_1_oik", 1000, 1500, "TALO", None, None),
            ("ID_1_vas", 1000, 1500, "OS:tuo", None, None),
        ],
        media=["CFINSL2014_011_01.mp4"],
    )
    write_video(c["video"] / "CFINSL2014_011_01.mp4", frames=50)
    assert _import(c) == 0
    rows = read_manifest(c["root"] / "manifest.jsonl")
    assert sorted((r["gloss"], r["hands"]) for r in rows) == [("OS:tuo", "left"), ("TALO", "right")]


def test_rows_name_their_video_by_content(corpus: dict[str, Path]) -> None:
    assert _import(corpus) == 0
    for r in read_manifest(corpus["root"] / "manifest.jsonl"):
        assert r["video_sha256"] == sha256_file(corpus["video"] / r["video_path"])


def test_signbank_reimport_replaces_its_rows(corpus: dict[str, Path]) -> None:
    export = write_jsonl(
        corpus["tmp"] / "signbank" / "export.jsonl",
        [
            {"id": 41, "gloss": "TALO", "language": "fse", "videos": [{"url": "https://x/a.mp4"}]},
            {"id": 77, "gloss": "KOIRA", "language": "fse", "videos": [{"url": "https://x/b.mp4"}]},
        ],
    )
    args = ["import", "signbank", "--source", str(export), "--out", str(corpus["root"])]
    assert main(args) == 0
    assert _import(corpus) == 0
    assert main(args) == 0
    rows = read_manifest(corpus["root"] / "manifest.jsonl")
    assert [r["sign_id"] for r in rows if r["source"] == "signbank"] == [
        "signbank:41",
        "signbank:77",
    ]
    assert len({r["clip_id"] for r in rows}) == len(rows) == 10
