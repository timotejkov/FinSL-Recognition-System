"""Speed benchmark of the landmark backend, with a description of the machine it ran on.

The benchmark feeds frames from a video file or camera to the backend one by one and
reports the sustained frames per second and the time per frame. Landmark extraction is by
far the slowest stage of recognition, so its speed decides whether a machine can follow a
camera in real time.

The report also says whether the machine meets the minimum the project aims to support:
a 64-bit CPU with four physical cores (x86-64 with AVX2, or ARM64) and 8 GB of memory.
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

from .errors import InputMissingError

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
    """CPU, memory, operating system and Python of this machine."""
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
        # The backend pulls frames one at a time, so the time between two pulls is the
        # time it spent on a frame.
        last = time.perf_counter()
        for item in frame_list:
            yield item
            now = time.perf_counter()
            lat.append((now - last) * 1000.0)
            last = now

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
