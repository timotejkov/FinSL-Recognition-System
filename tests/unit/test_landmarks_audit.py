import json
from pathlib import Path

import numpy as np
import pytest

from finsl.cli import main
from finsl.landmarks.format import LandmarkSequence
from finsl.schemas_api import validation_errors

from .conftest import PRIVACY, write_video

pytest.importorskip("cv2")


def _setup(corpus: dict[str, Path]) -> None:
    # Video 01: signer 1 sits in the left half (image left = their right hand region of the crop).
    # Lit pattern: frames 0-49 everything lit, frames 50-99 dark -> hands absent.
    write_video(
        corpus["video"] / "CFINSL2014_011_01.mp4",
        frames=100,
        fps=25.0,
        bright=lambda i: {"all": i < 50},
    )
    assert (
        main(
            [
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
        == 0
    )


def _extract(corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> dict:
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
    assert rc == 0
    return json.loads(capsys.readouterr().out)


def test_extract_once_then_cached(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(corpus)
    first = _extract(corpus, capsys)
    assert validation_errors("finsl.extract/1", first) == []
    # Two videos x two crops (joint view, two signers).
    assert first["videos_total"] == 4 and first["extracted"] == 4 and first["failed"] == 0
    second = _extract(corpus, capsys)
    assert second["extracted"] == 0 and second["cached"] == 4


def test_cache_entry_format(corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    _setup(corpus)
    _extract(corpus, capsys)
    entries = sorted((corpus["root"] / "cache").glob("*/*.npz"))
    seq = LandmarkSequence.load(entries[0])
    assert seq.parts["face"].shape[1:] == (478, 3)
    assert seq.parts["pose"].shape[1:] == (33, 4)
    assert np.all(np.diff(seq.t_ms) > 0)
    # Missing parts are NaN, never zero (FR-PRE-02).
    absent = ~seq.present("right_hand")
    if absent.any():
        assert np.isnan(seq.parts["right_hand"][absent]).all()
    assert seq.meta["backend"]["name"] == "synthetic"
    assert seq.meta["video"]["fps"] == pytest.approx(25.0)


def _cfg(corpus: dict[str, Path], signer_map: bool) -> Path:
    """Config with section 8.4 thresholds scaled to the two-file fixture."""
    lines = ["audit: {min_tokens: 2, min_signers: 1}"]
    if not signer_map:
        # Without a signer map or a recognised file name, signer IDs fall back to the session.
        lines.append("cfinsl: {filename_signer_pattern: null}")
    else:
        m = corpus["tmp"] / "signers.csv"
        m.write_text(
            "eaf_stem,participant,signer_id\n"
            + "".join(f"CFINSL2014_011_0{f},{p},S{p}\n" for f in (1, 2) for p in (1, 2)),
            encoding="utf-8",
        )
        lines.append(f"cfinsl: {{signer_map: '{m}'}}")
    cfg = corpus["tmp"] / ("cfg-map.yaml" if signer_map else "cfg.yaml")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _reimport(corpus: dict[str, Path], cfg: Path) -> None:
    args = ["import", "cfinsl", "--eaf", str(corpus["eaf"]), "--video", str(corpus["video"])]
    args += ["--out", str(corpus["root"]), "--privacy-notice", PRIVACY]
    assert main(["--config", str(cfg), *args]) == 0


def _audit(corpus: dict[str, Path], cfg: Path, out: Path) -> dict:
    rc = main(
        [
            "--config",
            str(cfg),
            "audit",
            "--manifest",
            str(corpus["root"] / "manifest.jsonl"),
            "--cache",
            str(corpus["root"] / "cache"),
            "--backend",
            "synthetic",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    return json.loads(out.read_text())


def _check(cfg: Path | None, *args: str) -> tuple[int, dict]:
    out = Path(args[args.index("--out") + 1])
    rc = main([*(["--config", str(cfg)] if cfg else []), "check", *args])
    return rc, json.loads(out.read_text())


def test_audit_and_checks(corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    _setup(corpus)
    _extract(corpus, capsys)
    reports = corpus["root"] / "reports"
    audit = reports / "audit.json"
    cfg = _cfg(corpus, signer_map=False)
    _reimport(corpus, cfg)
    doc = _audit(corpus, cfg, audit)
    assert validation_errors("finsl.audit/1", doc) == []
    # Placeholder PARTICIPANT attributes give session-derived signer IDs: data-audit blocks.
    assert doc["signer_id_session_fallback_tokens"] > 0
    rc, da = _check(cfg, "data-audit", "--audit", str(audit), "--out", str(reports / "da.json"))
    assert rc == 3 and da["status"] == "blocked" and "signer_map" in da["pending_on"]

    # Re-import with a signer map: IDs come from the map, the cache stays valid.
    cfg = _cfg(corpus, signer_map=True)
    _reimport(corpus, cfg)
    doc = _audit(corpus, cfg, audit)
    assert doc["signer_id_session_fallback_tokens"] == 0
    # TALO: 2 tokens (both files, signer 1); KOIRA: 2 tokens (signer 2).
    # Ties on tokens and signers are ranked by key: gloss:KOIRA < signbank:41 (TALO).
    assert [c["gloss"] for c in doc["candidates"]] == ["KOIRA", "TALO"]
    assert doc["candidates"][1]["sign_id"] == "signbank:41"
    assert doc["candidate_signs"] == 2
    assert doc["fingerspelled_tokens"] == 1
    assert doc["video"]["fps"] == {"25": 2}
    assert doc["video"]["camera_views"] == {"joint": 4}
    h = doc["hands_detected_share"]
    # Only lexical tokens are eligible: TALO and KOIRA in each of the two files.
    assert h["tokens_eligible"] == 4 and h["tokens_measured"] == 4 and h["coverage"] == 1.0
    assert 0 < h["overall"] <= 1
    assert doc["cache_bytes"] > 0

    rc, da = _check(cfg, "data-audit", "--audit", str(audit), "--out", str(reports / "da.json"))
    assert rc == 1 and da["status"] == "fail" and da["metrics"]["candidate_signs"] == 2
    assert "S-pot" in da["decision"]
    rc, da = _check(
        cfg,
        "data-audit",
        "--audit",
        str(audit),
        "--min-candidates",
        "2",
        "--out",
        str(reports / "da.json"),
    )
    assert rc == 0 and da["metrics"]["proposed_model_fps"] == 25.0
    # The same audit cannot decide the check under the default 20-token, 5-signer rule.
    rc, da = _check(None, "data-audit", "--audit", str(audit), "--out", str(reports / "da.json"))
    assert rc == 3 and da["status"] == "blocked" and "thresholds" in da["decision"]

    lq_out = reports / "landmark-quality.json"
    rc, lq = _check(cfg, "landmark-quality", "--audit", str(audit), "--out", str(lq_out))
    assert validation_errors("finsl.check/1", lq) == []
    assert lq["metrics"]["hands_detected_share"] == h["overall"]
    assert rc == (0 if h["overall"] >= 0.8 else 1)


def test_landmark_quality_blocks_on_partial_coverage(
    corpus: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _setup(corpus)
    capsys.readouterr()
    # Extract only one of the four (video, crop) units.
    assert (
        main(
            [
                "landmarks",
                "extract",
                "--manifest",
                str(corpus["root"] / "manifest.jsonl"),
                "--cache",
                str(corpus["root"] / "cache"),
                "--backend",
                "synthetic",
                "--limit",
                "1",
                "--quiet",
            ]
        )
        == 0
    )
    reports = corpus["root"] / "reports"
    cfg = _cfg(corpus, signer_map=False)
    doc = _audit(corpus, cfg, reports / "audit.json")
    h = doc["hands_detected_share"]
    assert 0 < h["coverage"] < 0.95 and h["overall"] is not None
    rc, lq = _check(
        cfg,
        "landmark-quality",
        "--audit",
        str(reports / "audit.json"),
        "--out",
        str(reports / "lq.json"),
    )
    assert rc == 3 and lq["status"] == "blocked" and "cover" in lq["decision"]


def test_hands_share_exact(tmp_path: Path) -> None:
    """Hand-built cache entry: right hand present in 3 of 4 token frames."""
    from finsl.audit import run_audit
    from finsl.landmarks.cache import entry_path

    n = 10
    t = np.arange(n, dtype=np.int64) * 40
    parts = {
        "pose": np.zeros((n, 33, 4), np.float32),
        "face": np.zeros((n, 478, 3), np.float32),
        "left_hand": np.full((n, 21, 3), np.nan, np.float32),
        "right_hand": np.zeros((n, 21, 3), np.float32),
    }
    parts["right_hand"][5] = np.nan
    sha = "a" * 64
    seq = LandmarkSequence(
        t,
        parts,
        {
            "video_sha256": sha,
            "crop": None,
            "camera_view": "single",
            "video": {"fps": 25.0, "width": 1920, "height": 1080, "n_frames": n},
            "backend": {"name": "x", "version": "1", "config": {}},
        },
    )
    seq.save(entry_path(tmp_path, "k" * 64))
    row = {
        "schema": "finsl.manifest/1",
        "clip_id": "c1",
        "source": "cfinsl-p1",
        "source_version": "1",
        "licence": "L",
        "signer_id": "S1",
        "fold": 0,
        "sign_id": None,
        "gloss": "TALO",
        "category": "lexical",
        "video_path": "v.mp4",
        "video_sha256": sha,
        "start_ms": 120,
        "end_ms": 280,
        "camera_view": "single",
        "hands": "right",
        "crop": None,
    }
    both = dict(row, clip_id="c2", hands="both")
    doc = run_audit([row, both], cache_dir=tmp_path, min_tokens=1, min_signers=1)
    # Frames at 120, 160, 200, 240 ms; frame 5 (200 ms) lacks the right hand.
    h = doc["hands_detected_share"]
    assert h["frames_measured"] == 8
    assert h["overall"] == pytest.approx(3 / 8)  # "both" never satisfied: left hand absent
    assert h["any_hand"] == pytest.approx(6 / 8)
    assert doc["video"]["resolutions"] == {"1920x1080": 1}
