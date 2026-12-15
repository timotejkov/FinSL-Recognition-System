"""Run many finsl training commands at once on rented GPUs (https://modal.com).

Each line of a jobs file is one training:

    <name><TAB><command>

for example

    fold0-seed0	finsl model fit --store stores/corpus --audit stores/audit.json --out runs/fold0-seed0

Commands run with the data volume as working directory, so every path in them is relative
to the volume: feature stores under ``stores/``, results under ``runs/<name>``. The code
that runs is the package of the checkout named by FINSL_REPO (default: the current
directory) as it is on disk, uncommitted changes included; its commit, changed files and
diff are saved next to each result. Training settings must name the device ``auto`` or
``cuda``.

Once:      pip install modal && modal setup
Data up:   modal volume put finsl-data <local store dir> stores/<name>
Run:       FINSL_REPO=<checkout> modal run --detach scripts/modal_train.py --jobs jobs.tsv
Results:   modal volume get finsl-data runs/<name> <local dir>

Start a sweep as one run with many jobs: several runs started in the same second are
refused. Leave the command running until it has listed every training; with ``--detach``
the trainings already started finish even if the connection drops. A training still
running after FINSL_HOURS (default 6) is stopped. Each training gets its own GPU and up to ten run at once. Measured with the
209-sign recipe (60 epochs): about 10 minutes for a training on the default T4. Putting
four trainings on one larger GPU (FINSL_GPU=L4 FINSL_PER_GPU=4) costs the same for each
training and takes twice as long; four on one T4 gains nothing, and more processor cores
(FINSL_CORES) change nothing.

The volume is storage at a third party. Put there only what the terms of your data allow.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(os.environ.get("FINSL_REPO", ".")).resolve()
GPU = os.environ.get("FINSL_GPU", "T4")
# A training keeps under one processor core busy and holds under 1 GB of memory.
PER_GPU = int(os.environ.get("FINSL_PER_GPU", "1"))
# Processor cores per training, on top of one for the container.
CORES = int(os.environ.get("FINSL_CORES", "1"))
HOURS = int(os.environ.get("FINSL_HOURS", "6"))

app = modal.App("finsl-train")
data = modal.Volume.from_name("finsl-data", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")  # for OpenCV, which finsl imports
    .pip_install("torch>=2.4", "pyarrow>=14")
    # Only what the package is built from: a checkout may hold data folders beside it.
    .add_local_dir(REPO / "src", "/repo/src", copy=True, ignore=["**/__pycache__"])
    .add_local_file(REPO / "pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(REPO / "README.md", "/repo/README.md", copy=True)
    .add_local_file(REPO / "LICENSE", "/repo/LICENSE", copy=True)
    .run_commands("pip install /repo")
)


def _code_version() -> dict[str, str]:
    """Commit, changed files and diff of the checkout, read where ``modal run`` is started.
    New files show in the list of changed files only, not in the diff."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        ).stdout

    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "changed": git("status", "--short", "--", "src", "pyproject.toml"),
        "diff": git("diff", "HEAD", "--", "src", "pyproject.toml"),
    }


@app.function(
    image=image,
    gpu=GPU,
    cpu=PER_GPU * CORES + 1,
    memory=2048 * PER_GPU + 2048,
    volumes={"/data": data},
    timeout=HOURS * 3600,
    max_containers=10,
)
def train(jobs: list[tuple[str, str]], code: dict[str, str]) -> list[dict[str, object]]:
    """Run the jobs of one container side by side and return how each ended."""
    running = []
    for name, command in jobs:
        notes = Path("/data/runs") / name
        notes.mkdir(parents=True, exist_ok=True)
        (notes / "cloud-command.txt").write_text(command + "\n")
        (notes / "cloud-code.txt").write_text("\n".join(code.values()))
        log = (notes / "cloud-log.txt").open("w")
        process = subprocess.Popen(
            shlex.split(command), cwd="/data", stdout=log, stderr=subprocess.STDOUT
        )
        running.append((name, notes, log, process, time.time()))
    results: list[dict[str, object]] = []
    for name, notes, log, process, t0 in running:
        status = process.wait()
        log.close()
        tail = (notes / "cloud-log.txt").read_text().splitlines()[-5:]
        results.append(
            {"name": name, "exit": status, "minutes": (time.time() - t0) / 60, "tail": tail}
        )
    data.commit()
    return results


def read_jobs(path: Path) -> list[tuple[str, str]]:
    jobs = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        name, tab, command = line.partition("\t")
        name, command = name.strip(), command.strip()
        if not tab or not name or Path(name).name != name:
            raise SystemExit(f"{path}:{n}: expected <name><TAB><command>, name without slashes")
        try:
            program = shlex.split(command)[:1]
        except ValueError as e:
            raise SystemExit(f"{path}:{n}: {e}") from e
        if program != ["finsl"]:
            raise SystemExit(f"{path}:{n}: a job is a finsl command")
        jobs.append((name, command))
    if not jobs:
        raise SystemExit(f"{path}: no jobs")
    names = [name for name, _ in jobs]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: job names must be unique (they name the result folders)")
    return jobs


@app.local_entrypoint()
def main(jobs: str) -> None:
    todo = read_jobs(Path(jobs))
    code = _code_version()
    changed = " + uncommitted changes" if code["changed"] else ""
    print(f"{len(todo)} trainings, {PER_GPU} per {GPU}, code {code['commit'][:7]}{changed}")
    packs = [todo[i : i + PER_GPU] for i in range(0, len(todo), PER_GPU)]
    failed = 0
    for pack in train.starmap(
        [(pack, code) for pack in packs], order_outputs=False, return_exceptions=True
    ):
        if isinstance(pack, Exception):
            failed += 1
            print(f"FAILED  a container: {pack!r}")
            continue
        for result in pack:
            ok = result["exit"] == 0
            failed += not ok
            print(f"{'done  ' if ok else 'FAILED'}  {result['name']}  {result['minutes']:.1f} min")
            if not ok:
                print("    " + "\n    ".join(result["tail"]))
    if failed:
        raise SystemExit(f"{failed} trainings or containers failed, of {len(todo)} trainings")
