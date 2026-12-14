import json
from pathlib import Path

import numpy as np
import pytest

from finsl.benchmark import benchmark
from finsl.cli import main
from finsl.errors import InputMissingError

from .conftest import write_video


def test_benchmark_reports_the_machine_and_the_speed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = write_video(tmp_path / "b.avi", frames=40)
    out = tmp_path / "benchmark.json"
    args = ["benchmark", "--video", str(video), "--backend", "synthetic", "--frames", "40"]
    assert main([*args, "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == doc
    for key in ("cpu_model", "physical_cores", "ram_gb", "os", "python", "backend_version"):
        assert key in doc["machine"]
    assert isinstance(doc["machine"]["meets_minimum"], bool)
    assert doc["benchmark"]["frames_measured"] == 30  # 40 frames less 10 of warm-up
    assert doc["benchmark"]["fps_sustained"] > 0 and doc["benchmark"]["frame_ms_p95"] > 0


def test_benchmark_needs_more_frames_than_its_warm_up() -> None:
    frames = [(i * 40, np.zeros((4, 4, 3), np.uint8)) for i in range(5)]
    with pytest.raises(InputMissingError):
        benchmark(object(), frames)


def test_benchmark_needs_a_source() -> None:
    with pytest.raises(SystemExit) as e:
        main(["benchmark"])
    assert e.value.code == 2
