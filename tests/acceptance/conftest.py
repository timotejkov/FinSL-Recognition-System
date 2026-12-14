"""pytest configuration for the M0 acceptance tests.

Run them on synthetic data (no corpus needed):
    pytest tests/acceptance
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from .finsl_cli import Finsl, resolve_base_command

HERE = Path(__file__).parent


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("finsl-acceptance")
    group.addoption("--finsl-cmd", default=None, help="Command that runs the finsl CLI (default: finsl on PATH, or python -m finsl).")
    group.addoption("--require-impl", action="store_true", help="Fail, instead of skip, when the finsl package is not installed.")
    group.addoption("--trace-matrix", default=None, help="Write a JSON traceability matrix (scenario -> requirement IDs) to this path.")


def pytest_configure(config: pytest.Config) -> None:
    for marker, text in {
        "contract": "runs on synthetic data; no corpus access needed",
        "mediapipe": "needs the landmark backend installed",
        "slow": "takes more than a few seconds",
        "req": "requirement ID the scenario verifies",
    }.items():
        config.addinivalue_line("markers", f"{marker}: {text}")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    base = resolve_base_command(config.getoption("--finsl-cmd"))
    missing_impl = base is None and not config.getoption("--require-impl")
    has_mediapipe = importlib.util.find_spec("mediapipe") is not None
    for item in items:
        if missing_impl:
            item.add_marker(pytest.mark.skip(reason="finsl is not installed; pass --require-impl to fail instead"))
        if "mediapipe" in item.keywords and not has_mediapipe:
            item.add_marker(pytest.mark.skip(reason="mediapipe is not installed"))


@pytest.fixture
def finsl(request: pytest.FixtureRequest, tmp_path: Path) -> Finsl:
    base = resolve_base_command(request.config.getoption("--finsl-cmd"))
    if base is None:
        pytest.fail("finsl is not installed (python -m finsl and finsl on PATH both unavailable)")
    return Finsl(base, cwd=tmp_path)


@pytest.fixture(scope="session")
def _landmark_model(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> None:
    if os.environ.get("FINSL_HOLISTIC_MODEL"):
        return
    base = resolve_base_command(request.config.getoption("--finsl-cmd"))
    if base is None:
        return
    result = Finsl(base, cwd=tmp_path_factory.mktemp("model")).fetch_model()
    if result.code != 0:
        pytest.fail(f"could not fetch the landmark model\n{result.describe()}")


@pytest.fixture(autouse=True)
def _model_for_landmark_tests(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("mediapipe"):
        request.getfixturevalue("_landmark_model")


@pytest.fixture
def ctx(tmp_path: Path) -> dict:
    """State shared by the steps of one scenario."""
    root = tmp_path / "root"
    return {
        "tmp": tmp_path,
        "eaf_dir": tmp_path / "corpus" / "eaf",
        "video_dir": tmp_path / "corpus" / "video",
        "root": root,
        "manifest": root / "manifest.jsonl",
        "cache": tmp_path / "cache",
        "reports": tmp_path / "reports",
        "sessions": {},
        "signers": {},
        "results": [],
        "snapshots": {},
    }


REQUIREMENT_TAG = re.compile(r"^((FR|NFR|PRD)_[A-Z0-9_]+|G[0-9]+)$")


def pytest_bdd_apply_tag(tag: str, function) -> bool | None:
    """Requirement tags such as @FR_DAT_01 become pytest.mark.req("FR-DAT-01")."""
    if REQUIREMENT_TAG.match(tag):
        req = tag.replace("_", "-") if not tag.startswith("PRD_") else "PRD " + tag[4:].replace("_", ".")
        pytest.mark.req(req)(function)
        return True
    return None


def pytest_collection_finish(session: pytest.Session) -> None:
    path = session.config.getoption("--trace-matrix")
    if not path:
        return
    matrix = []
    for item in session.items:
        reqs = sorted({m.args[0] for m in item.iter_markers("req")})
        tiers = sorted(t for t in ("contract", "mediapipe", "slow") if t in item.keywords)
        matrix.append({"test": item.nodeid, "scenario": item.name, "requirements": reqs, "tiers": tiers})
    Path(path).write_text(json.dumps({"schema": "finsl.trace/1", "items": matrix}, indent=2), encoding="utf-8")


# Step definitions live in steps/ and are registered here so that every
# feature file can use them.
from .steps.common import *  # noqa: E402,F401,F403
from .steps.import_steps import *  # noqa: E402,F401,F403
from .steps.audit_steps import *  # noqa: E402,F401,F403
