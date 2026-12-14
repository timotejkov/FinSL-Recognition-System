"""Exit codes and output of the command-line tool as a process."""

import json
import subprocess
import sys
from pathlib import Path

import finsl


def _finsl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "finsl", *args], capture_output=True, text=True)


def test_version() -> None:
    done = _finsl("--version")
    assert done.returncode == 0 and done.stdout.strip() == f"finsl {finsl.__version__}"


def test_result_is_json_on_standard_output() -> None:
    done = _finsl("schema")
    assert done.returncode == 0 and "finsl.manifest/1" in json.loads(done.stdout)


def test_wrong_usage_exits_with_2() -> None:
    done = _finsl("audit")
    assert done.returncode == 2 and "--manifest" in done.stderr


def test_unreadable_input_exits_with_2(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("not json\n")
    done = _finsl("audit", "--manifest", str(manifest))
    assert done.returncode == 2 and done.stdout == "" and "invalid JSON" in done.stderr


def test_missing_input_exits_with_3(tmp_path: Path) -> None:
    done = _finsl("audit", "--manifest", str(tmp_path / "none.jsonl"))
    assert done.returncode == 3 and "finsl: error:" in done.stderr
