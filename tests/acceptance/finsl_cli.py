"""Adapter between the acceptance tests and the `finsl` command-line interface.

Every command name, flag and exit code the M0 acceptance tests depend on is
defined here, so an interface change touches this file only.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_USAGE = 2
EXIT_MISSING_INPUT = 3

CHECK_NAMES = (
    "data-audit",
    "landmark-quality",
    "hardware-benchmark",
    "landmark-compat",
    "transfer",
    "test-signers",
)

# Checks that decide the M0 gate. "transfer" decides M1 and "test-signers" M2.
M0_GATING_CHECKS = ("data-audit", "landmark-quality", "hardware-benchmark", "landmark-compat")

# Keyword arguments of Finsl.check() mapped to CLI flags.
CHECK_INPUT_FLAGS = {
    "audit": "--audit",
    "video": "--video",
    "camera": "--camera",
    "frames": "--frames",
    "reference": "--reference",
    "results": "--results",
    "roster": "--roster",
}


@dataclass
class Result:
    args: list[str]
    code: int
    stdout: str
    stderr: str

    def json(self) -> Any:
        return json.loads(self.stdout)

    def describe(self) -> str:
        return (
            f"$ {' '.join(shlex.quote(a) for a in self.args)}\n"
            f"exit {self.code}\n--- stdout ---\n{self.stdout[-4000:]}\n"
            f"--- stderr ---\n{self.stderr[-4000:]}"
        )


def resolve_base_command(override: str | None = None) -> list[str] | None:
    """Return the command that runs the CLI, or None when it is not installed."""
    if override:
        return shlex.split(override)
    env = os.environ.get("FINSL_CMD")
    if env:
        return shlex.split(env)
    exe = shutil.which("finsl")
    if exe:
        return [exe]
    probe = subprocess.run(
        [sys.executable, "-c", "import finsl"], capture_output=True, text=True
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", "finsl"]
    return None


class Finsl:
    def __init__(self, base: list[str], cwd: Path, timeout: float = 1800):
        self.base = base
        self.cwd = cwd
        self.timeout = timeout
        self.history: list[Result] = []

    def run(self, *args: str | Path) -> Result:
        argv = [*self.base, *(str(a) for a in args)]
        env = dict(os.environ)
        env.setdefault("PYTHONHASHSEED", "0")
        proc = subprocess.run(
            argv,
            cwd=self.cwd,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=env,
        )
        result = Result(argv, proc.returncode, proc.stdout, proc.stderr)
        self.history.append(result)
        return result

    # Landmark backend model, fetched once and checked against its pinned SHA-256
    def fetch_model(self) -> Result:
        return self.run("landmarks", "fetch-model")

    # Data import (FR-DAT-01, FR-DAT-02)
    def import_cfinsl(self, eaf_dir: Path, video_dir: Path, out: Path) -> Result:
        return self.run("import", "cfinsl", "--eaf", eaf_dir, "--video", video_dir, "--out", out)

    def import_signbank(self, source: Path, out: Path) -> Result:
        return self.run("import", "signbank", "--source", source, "--out", out)

    # Landmark cache (FR-DAT-05)
    def extract(self, manifest: Path, cache: Path) -> Result:
        return self.run("landmarks", "extract", "--manifest", manifest, "--cache", cache)

    # Audit (FR-DAT-03)
    def audit(
        self,
        manifest: Path,
        cache: Path,
        out: Path,
        min_tokens: int | None = None,
        min_signers: int | None = None,
    ) -> Result:
        args: list[str | Path] = ["audit", "--manifest", manifest, "--cache", cache, "--out", out]
        if min_tokens is not None:
            args += ["--min-tokens", str(min_tokens)]
        if min_signers is not None:
            args += ["--min-signers", str(min_signers)]
        return self.run(*args)

    # Phase 0 checks (PRD 9.3) and the M0 gate (PRD 12)
    def check(self, name: str, out: Path, **inputs: Any) -> Result:
        if name not in CHECK_NAMES:
            raise ValueError(f"unknown check {name!r}")
        args: list[str | Path] = ["check", name, "--out", out]
        for key, value in inputs.items():
            if value is None:
                continue
            args += [CHECK_INPUT_FLAGS[key], str(value)]
        return self.run(*args)

    def gate(self, reports: Path, out: Path, waivers: list[Path] | None = None) -> Result:
        extra: list[object] = []
        for w in waivers or []:
            extra += ["--waiver", w]
        return self.run("gate", "m0", "--reports", reports, "--out", out, *extra)


def report_path(reports: Path, check: str) -> Path:
    return reports / f"{check}.json"
