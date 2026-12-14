"""Fold assignment by recording group."""

import pytest

from finsl.data.folds import assign_folds
from finsl.errors import DataFormatError


def test_folds_keep_signers_absent_from_the_manifest() -> None:
    rows = [{"source": "cfinsl-p2", "signer_id": "B"}]
    folds = assign_folds(rows, {"A": 3})
    assert folds == {"A": 3, "B": 0}


def test_folds_keep_recording_partners_and_linked_signers_together() -> None:
    from finsl.data.folds import signer_groups

    def tok(s: str, eaf: str, n: int = 1) -> list[dict[str, str]]:
        return [{"source": "cfinsl-p1", "signer_id": s, "eaf_path": eaf}] * n

    rows = (
        tok("a1", "a.eaf", 50)
        + tok("a2", "a.eaf", 50)
        + tok("b1", "b.eaf", 40)
        + tok("b2", "b.eaf", 40)
        + tok("c1", "c.eaf", 30)
        + tok("d1", "d.eaf", 5)
    )
    folds = assign_folds(rows, n_folds=3)
    assert folds["a1"] == folds["a2"] and folds["b1"] == folds["b2"]
    assert len({folds["a1"], folds["b1"], folds["c1"]}) == 3
    linked = assign_folds(rows, n_folds=3, links=[["c1", "d1"]])
    assert linked["c1"] == linked["d1"]
    assert signer_groups(rows, [["c1", "d1"]]) == [["a1", "a2"], ["b1", "b2"], ["c1", "d1"]]
    # A new partner joins the fold of the signer already assigned.
    assert assign_folds(rows, {"a1": 2}, n_folds=3)["a2"] == 2
    # Links to signers without rows add no entries.
    assert "ghost" not in assign_folds(rows, n_folds=3, links=[["c1", "ghost"]])
    # A recording that joins two groups already in different folds is refused.
    joined = [*rows, *tok("a1", "z.eaf"), *tok("b1", "z.eaf")]
    with pytest.raises(DataFormatError, match="reassign"):
        assign_folds(joined, assign_folds(rows, n_folds=3), n_folds=3)
    assert len(set(assign_folds(joined, n_folds=3)[s] for s in ("a1", "a2", "b1", "b2"))) == 1


def test_fold_balance_warning() -> None:
    from finsl.data.folds import balance_warning

    rows = [{"source": "cfinsl-p1", "signer_id": "a"}] * 60 + [
        {"source": "cfinsl-p1", "signer_id": "b"}
    ] * 40
    assert balance_warning(rows, {"a": 0, "b": 1}) is not None
    even = [{"source": "cfinsl-p1", "signer_id": x} for x in "abcde"]
    assert balance_warning(even, {x: i for i, x in enumerate("abcde")}) is None
