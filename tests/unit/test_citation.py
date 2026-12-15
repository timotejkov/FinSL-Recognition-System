from pathlib import Path

import yaml

import finsl

CITATION = Path(__file__).parents[2] / "CITATION.cff"


def test_citation_version_is_the_package_version() -> None:
    citation = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    assert citation["version"] == finsl.__version__
