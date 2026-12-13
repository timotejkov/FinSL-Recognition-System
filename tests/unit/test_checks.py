import json
from pathlib import Path

import pytest

from finsl.cli import main
from finsl.phase0.base import CHECK_NAMES
from finsl.phase0.checks import check_hardware
from finsl.schemas_api import validation_errors


def _run(*args: str) -> tuple[int, dict]:
    out = Path(args[args.index("--out") + 1])
    rc = main(list(args))
    return rc, json.loads(out.read_text())


@pytest.mark.parametrize("name", CHECK_NAMES)
def test_every_check_is_blocked_without_inputs(name: str, tmp_path: Path) -> None:
    rc, doc = _run("check", name, "--out", str(tmp_path / f"{name}.json"))
    assert rc == 3
    assert doc["status"] == "blocked" and doc["pending_on"]
    assert validation_errors("finsl.check/1", doc) == []


def _cv_row(n: int, pretrained: bool, folds: list[float], **kw: object) -> dict[str, object]:
    return {
        "vocabulary_size": n,
        "pretrained": pretrained,
        "top5": sum(folds) / len(folds),
        "top5_folds": folds,
        "fold_ids": list(range(len(folds))),
        "seeds": 3,
        "complete": True,
        **kw,
    }


def _transfer(tmp_path: Path, runs: list[dict[str, object]]) -> tuple[int, dict]:
    res = tmp_path / "cv.json"
    res.write_text(json.dumps({"schema": "finsl.cv-results/2", "runs": runs}))
    return _run("check", "transfer", "--results", str(res), "--out", str(tmp_path / "t.json"))


def test_transfer(tmp_path: Path) -> None:
    rc, doc = _transfer(
        tmp_path,
        [
            _cv_row(30, True, [0.95, 0.92, 0.93, 0.91, 0.94]),
            _cv_row(40, True, [0.9, 0.88, 0.9, 0.89, 0.9]),
            _cv_row(30, False, [0.7, 0.6, 0.65, 0.7, 0.6]),
        ],
    )
    assert rc == 0 and doc["metrics"]["estimated_n_pretrained"] == 30
    assert doc["metrics"]["estimated_n_without_pretraining"] is None


def test_transfer_n_is_the_largest_size_with_every_smaller_size_passing(tmp_path: Path) -> None:
    good, bad = [0.95] * 5, [0.8] * 5
    rc, doc = _transfer(
        tmp_path,
        [_cv_row(30, True, good), _cv_row(40, True, bad), _cv_row(50, True, good)],
    )
    assert rc == 0 and doc["metrics"]["estimated_n_pretrained"] == 30
    rc, doc = _transfer(tmp_path, [_cv_row(30, True, bad), _cv_row(40, True, good)])
    assert rc == 1 and doc["metrics"]["estimated_n_pretrained"] is None


@pytest.mark.parametrize(
    "row",
    [
        _cv_row(30, True, [0.95]),  # one fold only
        _cv_row(30, True, [0.95] * 5, seeds=1),
        _cv_row(30, True, [0.95] * 5, complete=False),
        {
            "vocabulary_size": 30,
            "pretrained": True,
            "top5": 0.95,
            "top5_folds": [0.95] * 5,
            "fold_ids": [0, 1, 2, 3, 4],
        },
        _cv_row(30, True, [0.95] * 5, fold_ids=[0, 1, 2, 3, 5]),  # not the five folds
    ],
)
def test_transfer_is_blocked_on_incomplete_experiments(tmp_path: Path, row: dict) -> None:
    rc, doc = _transfer(tmp_path, [row])
    assert rc == 3 and doc["status"] == "blocked"
    assert doc["metrics"]["incomplete_rows"] == 1


def test_test_signers(tmp_path: Path) -> None:
    roster = tmp_path / "r.json"
    signers = [
        {"id": f"T{i}", "fluent": True, "consent": True, "in_training_data": False}
        for i in range(2)
    ]
    signers.append({"id": "T9", "fluent": True, "consent": False, "in_training_data": False})
    roster.write_text(json.dumps({"schema": "finsl.test-signers/1", "signers": signers}))
    rc, doc = _run(
        "check", "test-signers", "--roster", str(roster), "--out", str(tmp_path / "s.json")
    )
    assert rc == 3 and doc["metrics"] == {"listed": 3, "eligible": 2}
    signers[2]["consent"] = True
    roster.write_text(json.dumps({"schema": "finsl.test-signers/1", "signers": signers}))
    rc, doc = _run(
        "check", "test-signers", "--roster", str(roster), "--out", str(tmp_path / "s.json")
    )
    assert rc == 0 and doc["status"] == "pass"


SPEC = {"meets_minimum": True, "cpu_model": "x", "physical_cores": 4}


def test_hardware_needs_the_minimum() -> None:
    bench = {"fps_sustained": 25.0, "frame_ms_p95": 50.0}
    below = check_hardware({**SPEC, "meets_minimum": False}, bench, 20, 1000)
    assert below.status == "blocked"
    r = check_hardware(SPEC, bench, 20, 1000)
    assert r.status == "pass" and r.metrics["machine"]["within_reference_class"] is True
    slow = {"fps_sustained": 12.0, "frame_ms_p95": 90.0}
    assert check_hardware(SPEC, slow, 20, 1000).status == "fail"


def test_hardware_benchmark_synthetic(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from .conftest import write_video

    v = write_video(tmp_path / "b.avi", frames=40)
    rc, doc = _run(
        "check",
        "hardware-benchmark",
        "--video",
        str(v),
        "--backend",
        "synthetic",
        "--frames",
        "40",
        "--out",
        str(tmp_path / "hw.json"),
    )
    m = doc["metrics"]
    for key in (
        "cpu_model",
        "physical_cores",
        "avx2",
        "arm64",
        "ram_gb",
        "os",
        "python",
        "backend_version",
        "within_reference_class",
    ):
        assert key in m["machine"]
    assert m["fps_sustained"] > 0 and m["frame_ms_p95"] is not None
    if not m["machine"]["within_reference_class"]:
        assert doc["status"] == "blocked" and rc == 3


def test_landmark_compat(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    types, idx = [], []
    for t, n in (("face", 468), ("pose", 33), ("left_hand", 21), ("right_hand", 21)):
        types += [t] * n
        idx += list(range(n))
    f = tmp_path / "gislr.parquet"
    pq.write_table(
        pa.table(
            {
                "frame": [0] * len(types),
                "type": types,
                "landmark_index": idx,
                "x": [0.0] * len(types),
                "y": [0.0] * len(types),
                "z": [0.0] * len(types),
            }
        ),
        f,
    )
    rc, doc = _run(
        "check", "landmark-compat", "--reference", str(f), "--out", str(tmp_path / "c.json")
    )
    assert rc == 0 and doc["metrics"]["missing_required"] == []
    assert doc["metrics"]["subset_size"] == 21 + 21 + 25 + 40
    pq.write_table(
        pa.table(
            {
                "frame": [0],
                "type": ["pose"],
                "landmark_index": [0],
                "x": [0.0],
                "y": [0.0],
                "z": [0.0],
            }
        ),
        f,
    )
    rc, doc = _run(
        "check", "landmark-compat", "--reference", str(f), "--out", str(tmp_path / "c.json")
    )
    assert rc == 1 and "left_hand" in doc["metrics"]["missing_required"]
