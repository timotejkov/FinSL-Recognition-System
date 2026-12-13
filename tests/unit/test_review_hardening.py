"""Regression tests for the adversarial review of the M0 code: each test pins one finding."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl.cli import main
from finsl.data.folds import assign_folds
from finsl.data.manifest import merge_source, read_manifest
from finsl.errors import DataFormatError, InputMissingError
from finsl.phase0.checks import check_hardware, check_transfer
from finsl.phase0.gate import gate_m0
from finsl.phase0.hardware import benchmark, read_evidence

from .conftest import PRIVACY, write_eaf, write_video

CFG = {
    "checks": {
        "min_candidate_signs": 30,
        "min_hands_detected_share": 0.8,
        "min_landmark_coverage": 0.95,
        "min_fps": 20.0,
        "max_response_ms_p95": 1000.0,
    },
    "audit": {"min_tokens": 20, "min_signers": 5},
}


def _report(reports: Path, check: str, thresholds: dict[str, Any], **extra: Any) -> None:
    body = {
        "schema": "finsl.check/1",
        "check": check,
        "status": "pass",
        "decision": "ok",
        "pending_on": None,
        "metrics": {"candidate_signs": 30} if check == "data-audit" else {},
        "thresholds": thresholds,
        "inputs": extra.get("inputs", {}),
        "code_version": "test",
        "generated_at": "2026-01-01T00:00:00Z",
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{check}.json").write_text(json.dumps(body), encoding="utf-8")


def _all_pass(reports: Path) -> None:
    from finsl.phase0.gate import required_thresholds

    for check, t in required_thresholds(CFG).items():
        if check == "data-audit":
            _report(
                reports,
                check,
                {"min_candidate_signs": 30},
                inputs={"audit_thresholds": {"min_tokens": 20, "min_signers": 5}},
            )
        else:
            _report(reports, check, dict(t))
    _report(reports, "landmark-compat", {})


def _gate(reports: Path) -> dict[str, Any]:
    from finsl.phase0.gate import required_thresholds

    return gate_m0(reports, 30, required_thresholds(CFG))


# Finding 1: lowered thresholds cannot pass the gate.
def test_gate_passes_with_configured_thresholds(tmp_path: Path) -> None:
    _all_pass(tmp_path)
    assert _gate(tmp_path)["status"] == "pass"


@pytest.mark.parametrize(
    ("check", "thresholds", "inputs"),
    [
        ("landmark-quality", {"min_hands_detected_share": 0.1}, {}),
        ("landmark-quality", {"min_landmark_coverage": 0.1}, {}),
        ("hardware-benchmark", {"min_fps": 5, "max_response_ms_p95": 1000}, {}),
        ("hardware-benchmark", {"min_fps": 20, "max_response_ms_p95": 5000}, {}),
        ("data-audit", {"min_candidate_signs": 2}, {}),
        (
            "data-audit",
            {"min_candidate_signs": 30},
            {"audit_thresholds": {"min_tokens": 1, "min_signers": 1}},
        ),
    ],
)
def test_gate_blocks_weakened_thresholds(
    tmp_path: Path, check: str, thresholds: dict[str, Any], inputs: dict[str, Any]
) -> None:
    _all_pass(tmp_path)
    _report(tmp_path, check, thresholds, inputs=inputs)
    g = _gate(tmp_path)
    assert g["status"] == "blocked" and g["checks"][check] == "blocked"
    assert any("weaker" in p for p in g["pending_on"])


# Finding 3: folds never forget a signer.
def test_folds_keep_signers_absent_from_the_manifest() -> None:
    rows = [{"source": "cfinsl-p2", "signer_id": "B"}]
    folds = assign_folds(rows, {"A": 3})
    assert folds == {"A": 3, "B": 0}


def test_folds_keep_recording_partners_and_linked_signers_together() -> None:
    from finsl.data.folds import signer_groups

    def tok(s: str, eaf: str, n: int = 1) -> list[dict[str, str]]:
        return [{"source": "cfinsl-p1", "signer_id": s, "eaf_path": eaf}] * n

    rows = (
        tok("a1", "a.eaf", 50)
        + tok("a2", "a.eaf", 50)
        + tok("b1", "b.eaf", 40)
        + tok("b2", "b.eaf", 40)
        + tok("c1", "c.eaf", 30)
        + tok("d1", "d.eaf", 5)
    )
    folds = assign_folds(rows, n_folds=3)
    assert folds["a1"] == folds["a2"] and folds["b1"] == folds["b2"]
    assert len({folds["a1"], folds["b1"], folds["c1"]}) == 3
    linked = assign_folds(rows, n_folds=3, links=[["c1", "d1"]])
    assert linked["c1"] == linked["d1"]
    assert signer_groups(rows, [["c1", "d1"]]) == [["a1", "a2"], ["b1", "b2"], ["c1", "d1"]]
    # A new partner joins the fold of the signer already assigned.
    assert assign_folds(rows, {"a1": 2}, n_folds=3)["a2"] == 2
    # Links to signers without rows add no entries.
    assert "ghost" not in assign_folds(rows, n_folds=3, links=[["c1", "ghost"]])
    # A recording that joins two groups already in different folds is refused.
    joined = [*rows, *tok("a1", "z.eaf"), *tok("b1", "z.eaf")]
    with pytest.raises(DataFormatError, match="reassign"):
        assign_folds(joined, assign_folds(rows, n_folds=3), n_folds=3)
    assert len(set(assign_folds(joined, n_folds=3)[s] for s in ("a1", "a2", "b1", "b2"))) == 1


def test_fold_balance_warning() -> None:
    from finsl.data.folds import balance_warning

    rows = [{"source": "cfinsl-p1", "signer_id": "a"}] * 60 + [
        {"source": "cfinsl-p1", "signer_id": "b"}
    ] * 40
    assert balance_warning(rows, {"a": 0, "b": 1}) is not None
    even = [{"source": "cfinsl-p1", "signer_id": x} for x in "abcde"]
    assert balance_warning(even, {x: i for i, x in enumerate("abcde")}) is None


# Finding 4: clip_id collisions are errors, not silent overwrites.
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


# Finding 6: export paths cannot reach outside the export folder.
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


# Finding 7: hardware evidence is validated, never trusted by truthiness.
def _evidence(**over: Any) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "machine": {
            "meets_minimum": True,
            "physical_cores": 4,
            "ram_gb": 8.0,
            "instruction_set": "x86-64-avx2",
        },
        "benchmark": {"fps_sustained": 30.0, "frame_ms_p95": 40.0},
        "attested_not_above_minimum_class": True,
    }
    ev.update(over)
    return ev


def test_valid_evidence_passes() -> None:
    spec, bench, attested = read_evidence(_evidence(), "ev")
    assert check_hardware(spec, bench, attested, 20, 1000).status == "pass"


@pytest.mark.parametrize("value", ["no", "yes", 1, None])
def test_attestation_must_be_literally_true(value: Any) -> None:
    spec, bench, attested = read_evidence(_evidence(attested_not_above_minimum_class=value), "ev")
    assert attested is False
    assert check_hardware(spec, bench, attested, 20, 1000).status == "blocked"


def test_declared_minimum_is_recomputed() -> None:
    ev = _evidence()
    ev["machine"]["physical_cores"] = 2
    spec, bench, attested = read_evidence(ev, "ev")
    assert spec["meets_minimum"] is False
    assert check_hardware(spec, bench, attested, 20, 1000).status == "blocked"


@pytest.mark.parametrize(
    "ev",
    [
        [],
        {"machine": {}, "benchmark": None},
        {"machine": {"meets_minimum": "no"}, "benchmark": {"fps_sustained": 1, "frame_ms_p95": 1}},
        {"machine": {"meets_minimum": True}, "benchmark": {"fps_sustained": "fast"}},
    ],
)
def test_malformed_evidence_is_a_data_error(ev: Any) -> None:
    with pytest.raises(DataFormatError):
        read_evidence(ev, "ev")


# Finding 9: typed errors instead of crashes.
def test_benchmark_with_too_few_frames_is_missing_input() -> None:
    frames = [(i * 40, np.zeros((4, 4, 3), np.uint8)) for i in range(5)]
    with pytest.raises(InputMissingError):
        benchmark(object(), frames)


@pytest.mark.parametrize(
    "runs",
    [
        [],
        [{"vocabulary_size": 30, "pretrained": True, "top5_folds": []}],
        [{"vocabulary_size": 30, "pretrained": True}],
        [{"vocabulary_size": 30, "pretrained": "yes", "top5_folds": [0.9]}],
        [{"vocabulary_size": 30, "pretrained": True, "top5_folds": [93]}],
        [{"vocabulary_size": 30, "pretrained": True, "top5": 0.9, "top5_folds": [0.9]}],
        [
            {
                "vocabulary_size": 30,
                "pretrained": True,
                "top5": 0.9,
                "top5_folds": [0.9, 0.9],
                "fold_ids": [0, "a"],
            }
        ],
    ],
)
def test_malformed_cv_results_are_data_errors(tmp_path: Path, runs: list[Any]) -> None:
    p = tmp_path / "cv.json"
    p.write_text(json.dumps({"schema": "finsl.cv-results/2", "runs": runs}))
    with pytest.raises(DataFormatError):
        check_transfer(p, 0.9, 30)


# Findings 5, 8, 11, 14: CFinSL importer details.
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


# Finding 14: extraction refuses a video whose content no longer matches the manifest.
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


def test_uncertain_pointing_is_other() -> None:
    from finsl.data.glosses import classify

    assert classify("OS:minä", ("@epä",)).category == "other"
    assert classify("zzz_sa").category == "fingerspelling"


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
    # Conflicting metadata: neither IMDI nor the file name is trusted; data-audit will block.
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


# Gate waivers: a recorded decision may stand in for a check blocked for want of an input.
PENDING = "attestation of a minimum-class machine"


def _waiver(tmp_path: Path, check: str = "hardware-benchmark", **extra: Any) -> Path:
    p = tmp_path / f"waiver-{check}.json"
    doc = {
        "schema": "finsl.waiver/1",
        "gate": "m0",
        "check": check,
        "pending_on": PENDING,
        "decided_by": "maintainer",
        "decided_at": "2026-12-13",
        "reason": "interim benchmark above the minimum class",
        "follow_up": "benchmark on a minimum-class machine during M1",
        **extra,
    }
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _set_hardware(reports: Path, **fields: Any) -> None:
    p = reports / "hardware-benchmark.json"
    body = json.loads(p.read_text(encoding="utf-8"))
    body.update(fields)
    p.write_text(json.dumps(body), encoding="utf-8")


def _blocked_hardware(reports: Path, **metrics: Any) -> None:
    _all_pass(reports)
    _set_hardware(reports, status="blocked", pending_on=PENDING, metrics=metrics)


def _waived_gate(reports: Path, *waivers: Path) -> dict[str, Any]:
    from finsl.phase0.gate import read_waivers, required_thresholds

    return gate_m0(reports, 30, required_thresholds(CFG), read_waivers(list(waivers)))


def test_waiver_lets_the_gate_pass_while_the_check_stays_blocked(tmp_path: Path) -> None:
    reports = tmp_path / "r"
    _blocked_hardware(reports, fps=108.0, latency_p95_ms=12.0)
    assert _gate(reports)["status"] == "blocked"
    assert "waived" not in _gate(reports)  # unchanged output without waivers
    g = _waived_gate(reports, _waiver(tmp_path))
    assert g["status"] == "pass"
    assert g["checks"]["hardware-benchmark"] == "blocked"
    assert g["waived"][0]["check"] == "hardware-benchmark" and not g["pending_on"]
    assert len(g["waived"][0]["file"]["sha256"]) == 64 and g["unapplied_waivers"] == []


def test_waiver_with_real_blocked_hardware_reports(tmp_path: Path) -> None:
    """Blocked reports from the real producer: missing evidence, or unattested measurements."""
    reports = tmp_path / "r"
    _all_pass(reports)
    spec = {"meets_minimum": True}
    for bench, expect in (
        ({"fps_sustained": 108.0, "frame_ms_p95": 12.0}, "pass"),
        ({"fps_sustained": 3.0, "frame_ms_p95": 4000.0}, "blocked"),
    ):
        res = check_hardware(spec, bench, False, 20.0, 1000.0).to_dict()
        (reports / "hardware-benchmark.json").write_text(json.dumps(res), encoding="utf-8")
        w = _waiver(tmp_path, pending_on=res["pending_on"])
        g = _waived_gate(reports, w)
        assert g["status"] == expect, g
        if expect == "blocked":
            assert "miss the thresholds" in g["unapplied_waivers"][0]["reason"]


def test_waiver_is_bound_to_the_blocking_reason(tmp_path: Path) -> None:
    reports = tmp_path / "r"
    _blocked_hardware(reports)
    _set_hardware(reports, pending_on="something else")
    g = _waived_gate(reports, _waiver(tmp_path))
    assert g["status"] == "blocked" and g["unapplied_waivers"][0]["check"] == "hardware-benchmark"


@pytest.mark.parametrize("status", ["fail", "pass"])
def test_waiver_never_changes_a_decided_check(tmp_path: Path, status: str) -> None:
    reports = tmp_path / "r"
    _all_pass(reports)
    _set_hardware(reports, status=status)
    g = _waived_gate(reports, _waiver(tmp_path))
    assert g["status"] == status and g["waived"] == []
    assert "not 'blocked'" in g["unapplied_waivers"][0]["reason"]


def test_waiver_cannot_cover_weakened_thresholds_or_a_missing_report(tmp_path: Path) -> None:
    reports = tmp_path / "r"
    _blocked_hardware(reports)
    _set_hardware(reports, thresholds={"min_fps": 5, "max_response_ms_p95": 1000})
    w = _waiver(tmp_path)
    assert _waived_gate(reports, w)["status"] == "blocked"
    (reports / "hardware-benchmark.json").unlink()
    g = _waived_gate(reports, w)
    assert g["status"] == "blocked" and g["unapplied_waivers"]


def test_waiver_does_not_hide_another_blocked_or_failed_check(tmp_path: Path) -> None:
    reports = tmp_path / "r"
    _blocked_hardware(reports)
    body = json.loads((reports / "landmark-compat.json").read_text(encoding="utf-8"))
    body.update(status="blocked", pending_on="x")
    (reports / "landmark-compat.json").write_text(json.dumps(body), encoding="utf-8")
    assert _waived_gate(reports, _waiver(tmp_path))["status"] == "blocked"
    body["status"] = "fail"
    (reports / "landmark-compat.json").write_text(json.dumps(body), encoding="utf-8")
    assert _waived_gate(reports, _waiver(tmp_path))["status"] == "fail"


def test_invalid_or_duplicate_waivers_are_rejected(tmp_path: Path) -> None:
    from finsl.errors import ConfigError
    from finsl.phase0.gate import read_waivers

    with pytest.raises(DataFormatError):
        read_waivers([_waiver(tmp_path, reason="")])
    with pytest.raises(DataFormatError):
        read_waivers([_waiver(tmp_path, decided_at="yesterday!!")])
    (tmp_path / "a").mkdir()
    with pytest.raises(DataFormatError, match="second waiver"):
        read_waivers([_waiver(tmp_path / "a"), _waiver(tmp_path)])
    for check in ("transfer", "data-audit", "landmark-quality"):
        with pytest.raises(DataFormatError):
            read_waivers([_waiver(tmp_path, check=check)])
    with pytest.raises(ConfigError):
        read_waivers([tmp_path / "nope.json"])


def test_gate_cli_accepts_waivers(tmp_path: Path) -> None:
    reports = tmp_path / "r"
    _blocked_hardware(reports)
    w = _waiver(tmp_path)
    out = tmp_path / "gate.json"
    assert (
        main(["gate", "m0", "--reports", str(reports), "--out", str(out), "--waiver", str(w)]) == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "pass"
    missing = ["gate", "m0", "--reports", str(reports), "--out", str(out), "--waiver", "nope"]
    assert main(missing) == 2
