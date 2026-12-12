from pathlib import Path

import pytest

from finsl.data.eaf import parse_eaf
from finsl.errors import DataFormatError, InputMissingError

from .conftest import write_eaf


def test_parse_tiers_media_and_refs(tmp_path: Path) -> None:
    p = write_eaf(
        tmp_path / "a.eaf", [("ID_1_oik", 10, 20, "TALO", "x-41", "@neg")], media=["a.mp4"]
    )
    doc = parse_eaf(p)
    assert [m.basename for m in doc.media] == ["a.mp4"]
    t = doc.tiers["ID_1_oik"]
    assert t.participant == "P1"
    (a,) = t.annotations
    assert (a.start_ms, a.end_ms, a.value, a.cve_ref) == (10, 20, "TALO", "x-41")
    (c,) = doc.tiers["@_1_oik"].annotations
    assert c.ref == a.id and c.value == "@neg"


def test_missing_and_invalid(tmp_path: Path) -> None:
    with pytest.raises(InputMissingError):
        parse_eaf(tmp_path / "nope.eaf")
    bad = tmp_path / "bad.eaf"
    bad.write_text("<x>")
    with pytest.raises(DataFormatError):
        parse_eaf(bad)
    other = tmp_path / "other.eaf"
    other.write_text("<root/>")
    with pytest.raises(DataFormatError):
        parse_eaf(other)


def test_rejects_entity_expansion(tmp_path: Path) -> None:
    bomb = tmp_path / "bomb.eaf"
    bomb.write_text(
        '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><ANNOTATION_DOCUMENT>&a;</ANNOTATION_DOCUMENT>'
    )
    with pytest.raises(Exception):  # noqa: B017 - defusedxml raises its own error types
        parse_eaf(bomb)
