"""CFinSL importer: file matching, two-handed tokens, signer IDs and camera views."""

import json
from pathlib import Path
from typing import Any

import pytest

from finsl.cli import main
from finsl.data.manifest import read_manifest

from .conftest import PRIVACY, write_eaf, write_video


def _import(eaf_dir: Path, video_dir: Path, out: Path) -> dict[str, Any]:
    rc = main(
        [
            "import",
            "cfinsl",
            "--eaf",
            str(eaf_dir),
            "--video",
            str(video_dir),
            "--out",
            str(out),
            "--privacy-notice",
            PRIVACY,
        ]
    )
    assert rc == 0
    return json.loads((out / "import_report.json").read_text())


def test_stem_match_needs_a_delimiter(tmp_path: Path) -> None:
    write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_1.eaf", [("ID_1_oik", 100, 400, "TALO", None, None)]
    )
    write_video(tmp_path / "v" / "CFINSL2014_011_1.mp4", frames=20)
    write_video(tmp_path / "v" / "CFINSL2014_011_10.mp4", frames=20)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert [r["video_path"] for r in rows] == ["CFINSL2014_011_1.mp4"]


def test_time_origin_comes_from_the_matched_media(tmp_path: Path) -> None:
    eaf = write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_01.eaf",
        [
            ("ID_1_oik", 1000, 1400, "TALO", None, None),
            ("ID_1_oik", 100, 300, "KOIRA", None, None),  # before the video starts
        ],
        media=["other.wav", "CFINSL2014_011_01.mp4"],
    )
    xml = eaf.read_text(encoding="utf-8").replace(
        'RELATIVE_MEDIA_URL="./CFINSL2014_011_01.mp4"',
        'RELATIVE_MEDIA_URL="./CFINSL2014_011_01.mp4" TIME_ORIGIN="-500"',
    )
    eaf.write_text(xml, encoding="utf-8")
    write_video(tmp_path / "v" / "CFINSL2014_011_01.mp4", frames=50)
    report = _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert [(r["gloss"], r["start_ms"], r["end_ms"]) for r in rows] == [("TALO", 500, 900)]
    assert report["tokens_outside_video"] == 1


def test_two_handed_merge_ignores_inline_codes(tmp_path: Path) -> None:
    write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_01.eaf",
        [
            ("ID_1_oik", 1000, 1500, "TALO", None, None),
            ("ID_1_vas", 1000, 1500, "TALO@neg", None, None),
        ],
        media=["CFINSL2014_011_01.mp4"],
    )
    write_video(tmp_path / "v" / "CFINSL2014_011_01.mp4", frames=50)
    report = _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert report["two_handed_merged"] == 1
    assert [r["hands"] for r in rows] == ["both"]


def test_glosses_are_nfc_normalised(tmp_path: Path) -> None:
    decomposed = "PA\u0308IVA\u0308"  # PÄIVÄ with combining diaeresis
    write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_01.eaf",
        [("ID_1_oik", 1000, 1500, decomposed, None, None)],
        media=["CFINSL2014_011_01.mp4"],
    )
    write_video(tmp_path / "v" / "CFINSL2014_011_01.mp4", frames=50)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert rows[0]["gloss"] == "P\u00c4IV\u00c4"


# Extraction refuses a video whose content no longer matches the manifest.
def test_extract_rehashes_the_video(corpus: dict[str, Path], capsys: Any) -> None:
    _import(corpus["eaf"], corpus["video"], corpus["root"])
    write_video(corpus["video"] / "CFINSL2014_011_02.mp4", frames=41)  # changed after import
    capsys.readouterr()
    rc = main(
        [
            "landmarks",
            "extract",
            "--manifest",
            str(corpus["root"] / "manifest.jsonl"),
            "--cache",
            str(corpus["root"] / "cache"),
            "--backend",
            "synthetic",
            "--quiet",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert rc == 1 and summary["failed"] == 2  # both crops of the changed video
    assert all("differs from the manifest" in f["error"] for f in summary["failures"])


# Real CFinSL data: signer names come from the IMDI metadata beside each EAF.
IMDI = """<?xml version="1.0" encoding="UTF-8"?>
<METATRANSCRIPT xmlns="http://www.mpi.nl/IMDI/Schema/IMDI"><Session><MDGroup><Actors>
<Actor><Role>Speaker/Signer</Role><Name>011_2</Name><FullName>Pair 11 signer 2</FullName></Actor>
<Actor><Role>Speaker/Signer</Role><Name>011_1</Name><FullName>Pair 11 signer 1</FullName></Actor>
<Actor><Role>Interviewer</Role><Name>Someone Else</Name></Actor>
</Actors></MDGroup></Session></METATRANSCRIPT>"""


def test_signer_ids_come_from_imdi_metadata(tmp_path: Path) -> None:
    write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_03.eaf",
        [
            ("ID_1_oik", 1000, 1500, "TALO", None, None),
            ("ID_2_oik", 2000, 2500, "KOIRA", None, None),
        ],
        media=["CFINSL2014_011_03.mp4"],
    )
    (tmp_path / "eaf" / "CFINSL2014_011_03.imdi").write_text(IMDI, encoding="utf-8")
    write_video(tmp_path / "v" / "CFINSL2014_011_03.mp4", frames=80)
    report = _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    got = {(r["gloss"], r["signer_id"], r["signer_id_source"]) for r in rows}
    assert got == {
        ("TALO", "cfinsl-2014_011_1", "imdi"),
        ("KOIRA", "cfinsl-2014_011_2", "imdi"),
    }
    assert report["signer_id_session_fallback"] == []


def test_imdi_of_another_pair_is_rejected(tmp_path: Path) -> None:
    write_eaf(
        tmp_path / "eaf" / "CFINSL2015_023_03.eaf",
        [("ID_1_oik", 1000, 1500, "TALO", None, None)],
        media=["CFINSL2015_023_03.mp4"],
    )
    (tmp_path / "eaf" / "CFINSL2015_023_03.imdi").write_text(IMDI, encoding="utf-8")
    write_video(tmp_path / "v" / "CFINSL2015_023_03.mp4", frames=80)
    report = _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    # Conflicting metadata: neither IMDI nor the file name is trusted, and the audit counts the tokens.
    assert rows[0]["signer_id_source"] == "session"
    assert "differs" in report["imdi_rejected"][0]["reason"]
    assert report["signer_id_session_fallback"] != []


def test_unlinked_camera_is_reported(tmp_path: Path) -> None:
    stem = "CFINSL2014_015_05"
    write_eaf(
        tmp_path / "eaf" / f"{stem}.eaf",
        [("ID_2_oik", 100, 400, "TALO", None, None)],
        media=[f"{stem}_CAM1_0.mp4", f"{stem}_CAM3_0.mp4"],
    )
    write_video(tmp_path / "v" / f"{stem}_CAM1_0.mp4", frames=30)
    write_video(tmp_path / "v" / f"{stem}_CAM5_0.mp4", frames=30)  # CAM3 missing, CAM5 unlinked
    report = _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert rows[0]["video_path"].endswith("_CAM5_0.mp4")
    assert report["video_unlinked"] == [
        {"eaf": f"{stem}.eaf", "participant": "2", "video": f"{stem}_CAM5_0.mp4"}
    ]


def test_linked_video_wins_over_an_unruled_preview(tmp_path: Path) -> None:
    stem = "CFINSL2014_011_01"
    write_eaf(
        tmp_path / "eaf" / f"{stem}.eaf",
        [("ID_1_oik", 100, 400, "TALO", None, None)],
        media=[f"{stem}.mp4"],
    )
    write_video(tmp_path / "v" / f"{stem}.mp4", frames=30)
    write_video(tmp_path / "v" / f"{stem}_CAM1_0_small.mp4", frames=30)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert [r["video_path"] for r in rows] == [f"{stem}.mp4"]


@pytest.mark.parametrize(
    ("cams", "expected"),
    [
        (
            ["CAM1_0", "CAM1_0_small", "CAM2_0", "CAM3_0", "CAM4_0", "CAM5_0", "CAM6_0"],
            {"1": ("CAM2_0", "front", None), "2": ("CAM3_0", "front", None)},
        ),
        (
            ["CAM1_0", "CAM3_0", "CAM5_0", "CAM6_0"],
            {"1": ("CAM1_0", "wide-left", [0.0, 0.0, 0.5, 1.0]), "2": ("CAM3_0", "front", None)},
        ),
        (
            ["CAM1_0", "CAM1_0_small"],
            {
                "1": ("CAM1_0", "wide-left", [0.0, 0.0, 0.5, 1.0]),
                "2": ("CAM1_0", "wide-right", [0.5, 0.0, 1.0, 1.0]),
            },
        ),
    ],
)
def test_default_cfinsl_camera_layout(
    tmp_path: Path, cams: list[str], expected: dict[str, Any]
) -> None:
    stem = "CFINSL2014_011_03"
    write_eaf(
        tmp_path / "eaf" / f"{stem}.eaf",
        [("ID_1_oik", 100, 400, "TALO", None, None), ("ID_2_oik", 500, 800, "KOIRA", None, None)],
        media=[f"{stem}_CAM1_0.mp4", f"{stem}_CAM2_0.mp4", f"{stem}_CAM3_0.mp4"],
    )
    for cam in cams:
        write_video(tmp_path / "v" / stem / f"{stem}_{cam}.mp4", frames=30)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    got = {
        r["signer_id"][-1]: (
            Path(r["video_path"]).stem.split("_", 3)[-1],
            r["camera_view"],
            r["crop"],
        )
        for r in rows
    }
    assert got == expected


def test_imdi_without_the_participant_falls_back_to_the_file_name(tmp_path: Path) -> None:
    write_eaf(
        tmp_path / "eaf" / "CFINSL2014_011_03.eaf",
        [
            ("ID_1_oik", 1000, 1500, "TALO", None, None),
            ("ID_3_oik", 2000, 2500, "KOIRA", None, None),
        ],
        media=["CFINSL2014_011_03.mp4"],
    )
    (tmp_path / "eaf" / "CFINSL2014_011_03.imdi").write_text(IMDI, encoding="utf-8")
    write_video(tmp_path / "v" / "CFINSL2014_011_03.mp4", frames=80)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    got = {(r["signer_id"], r["signer_id_source"]) for r in rows}
    assert got == {("cfinsl-2014_011_1", "imdi"), ("cfinsl-2014_011_3", "filename")}


def test_one_signer_one_id_with_and_without_imdi(tmp_path: Path) -> None:
    for task, imdi in (("03", True), ("04", False)):
        stem = f"CFINSL2014_011_{task}"
        write_eaf(
            tmp_path / "eaf" / f"{stem}.eaf",
            [("ID_1_oik", 1000, 1500, "TALO", None, None)],
            media=[f"{stem}.mp4"],
        )
        if imdi:
            (tmp_path / "eaf" / f"{stem}.imdi").write_text(IMDI, encoding="utf-8")
        write_video(tmp_path / "v" / f"{stem}.mp4", frames=80)
    _import(tmp_path / "eaf", tmp_path / "v", tmp_path / "out")
    rows = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert {r["signer_id"] for r in rows} == {"cfinsl-2014_011_1"}
    assert {r["signer_id_source"] for r in rows} == {"imdi", "filename"}
