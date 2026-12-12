"""Machine specification and the minimum-hardware benchmark (PRD section 7.2).

The benchmark measures the landmark backend on a video file or camera: sustained frames per
second and the 95th-percentile time to process one frame. In phase 0 no recogniser exists
yet, so the response time measured is the landmark stage only; the recogniser's time is
added when the benchmark is repeated in M2.

A machine counts as the reference class only when it meets the minimum (detected
automatically) *and* does not exceed it in CPU class. The second part cannot be judged from
software alone, so the person running the benchmark must attest it; without that, the check
is blocked, never passed.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from ..errors import DataFormatError, InputMissingError

MIN_PHYSICAL_CORES = 4
MIN_RAM_GB = 8.0


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith(("model name", "hardware", "cpu model")):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if system == "Darwin":
        v = _sysctl("machdep.cpu.brand_string")
        if v:
            return v
    if system == "Windows":
        return platform.processor() or "unknown"
    return platform.processor() or "unknown"


def has_avx2() -> bool | None:
    system = platform.system()
    if system == "Linux":
        try:
            return " avx2 " in f" {Path('/proc/cpuinfo').read_text().replace(chr(10), ' ')} "
        except OSError:
            return None
    if system == "Darwin":
        v = _sysctl("machdep.cpu.leaf7_features")
        return None if v is None else "AVX2" in v.upper().split()
    if system == "Windows":
        try:
            import ctypes

            pf_avx2 = 40  # PF_AVX2_INSTRUCTIONS_AVAILABLE
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(pf_avx2))  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            return None
    return None


def machine_spec(backend_version: str | None = None) -> dict[str, Any]:
    arch = platform.machine().lower()
    is_arm64 = arch in ("arm64", "aarch64")
    avx2 = None if is_arm64 else has_avx2()
    cores = psutil.cpu_count(logical=False) or 0
    ram_gb = round(psutil.virtual_memory().total / 2**30, 1)
    meets = {
        "64_bit": sys.maxsize > 2**32,
        "isa": bool(is_arm64 or avx2),
        "physical_cores": cores >= MIN_PHYSICAL_CORES,
        "ram": ram_gb >= MIN_RAM_GB - 0.5,  # installed 8 GB reports slightly less
    }
    return {
        "cpu_model": cpu_model(),
        "arch": arch,
        "physical_cores": cores,
        "logical_cores": psutil.cpu_count(logical=True) or 0,
        "avx2": avx2,
        "arm64": is_arm64,
        "instruction_set": "arm64" if is_arm64 else ("x86-64-avx2" if avx2 else "x86-64"),
        "ram_gb": ram_gb,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "backend_version": backend_version,
        "meets_minimum": all(meets.values()),
        "minimum_checks": meets,
    }


def benchmark(
    backend: Any, frames: Iterable[tuple[int, np.ndarray]], warmup: int = 10
) -> dict[str, Any]:
    """Time the backend frame by frame. Returns fps and per-frame latency percentiles."""
    lat: list[float] = []
    frame_list = list(frames)
    if len(frame_list) <= warmup:
        raise InputMissingError(
            f"the benchmark needs more than {warmup} frames, got {len(frame_list)}"
        )

    def timed() -> Iterable[tuple[int, np.ndarray]]:
        nonlocal_t = [time.perf_counter()]
        for item in frame_list:
            yield item
            now = time.perf_counter()
            lat.append((now - nonlocal_t[0]) * 1000.0)
            nonlocal_t[0] = now

    t0 = time.perf_counter()
    backend.process(timed())
    total = time.perf_counter() - t0
    measured = np.asarray(lat[warmup:])
    n = len(measured)
    return {
        "frames": len(frame_list),
        "frames_measured": n,
        "fps_sustained": round(float(n / (measured.sum() / 1000.0)), 2) if n else None,
        "frame_ms_p50": round(float(np.percentile(measured, 50)), 2) if n else None,
        "frame_ms_p95": round(float(np.percentile(measured, 95)), 2) if n else None,
        "total_s": round(total, 3),
        "rss_peak_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
    }


def meets_minimum(spec: dict[str, Any]) -> bool:
    """Recompute the minimum-hardware test from a recorded machine spec."""
    cores, ram = spec.get("physical_cores"), spec.get("ram_gb")
    return (
        isinstance(cores, int)
        and not isinstance(cores, bool)
        and cores >= MIN_PHYSICAL_CORES
        and isinstance(ram, (int, float))
        and not isinstance(ram, bool)
        and ram >= MIN_RAM_GB - 0.5
        and spec.get("instruction_set") in ("arm64", "x86-64-avx2")
    )


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def read_evidence(ev: Any, source: str) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Validate benchmark evidence recorded on another machine.

    Returns ``(machine, benchmark, attested)``. The machine counts as meeting the minimum only
    when its recorded fields do, whatever its ``meets_minimum`` flag says, and the attestation
    counts only when it is literally ``true``.
    """
    if not isinstance(ev, dict):
        raise DataFormatError(f"{source}: hardware evidence must be a JSON object")
    machine, bench = ev.get("machine"), ev.get("benchmark")
    if not isinstance(machine, dict) or not isinstance(bench, dict):
        raise DataFormatError(f"{source}: evidence needs 'machine' and 'benchmark' objects")
    for key in ("fps_sustained", "frame_ms_p95"):
        if not _number(bench.get(key)):
            raise DataFormatError(f"{source}: benchmark.{key} must be a number")
    declared = machine.get("meets_minimum")
    if not isinstance(declared, bool):
        raise DataFormatError(f"{source}: machine.meets_minimum must be true or false")
    machine = {**machine, "meets_minimum": declared and meets_minimum(machine)}
    return machine, bench, ev.get("attested_not_above_minimum_class") is True
