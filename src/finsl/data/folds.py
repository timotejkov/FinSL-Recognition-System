"""Cross-validation folds by signer (PRD section 8.6).

All tokens of a signer are in one fold. Assignment is deterministic and greedy: signers
are taken in order of token count (largest first, ties by signer ID) and each goes to the
fold with the fewest tokens so far (ties to the lowest fold number). Signers already listed
in an existing ``folds.json`` keep their fold, even while they are absent from the manifest
(for example during a re-import of one part), so adding or re-importing data never moves a
signer between folds and published fold definitions stay valid.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..errors import DataFormatError
from ..io_utils import read_json, write_json
from .manifest import CORPUS_SOURCES

N_FOLDS = 5
SCHEMA = "finsl.folds/1"


def load_folds(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise DataFormatError(f"{path}: not a {SCHEMA} document")
    folds = doc.get("signers", {})
    if not all(isinstance(v, int) and 0 <= v < N_FOLDS for v in folds.values()):
        raise DataFormatError(f"{path}: fold numbers must be integers 0..{N_FOLDS - 1}")
    return dict(folds)


def assign_folds(
    rows: list[dict[str, Any]], existing: dict[str, int] | None = None, n_folds: int = N_FOLDS
) -> dict[str, int]:
    tokens = Counter(
        r["signer_id"] for r in rows if r.get("source") in CORPUS_SOURCES and r.get("signer_id")
    )
    folds = dict(existing or {})
    load = [0] * n_folds
    for s, f in folds.items():
        load[f] += tokens.get(s, 0)
    for signer in sorted((s for s in tokens if s not in folds), key=lambda s: (-tokens[s], s)):
        f = min(range(n_folds), key=lambda i: (load[i], i))
        folds[signer] = f
        load[f] += tokens[signer]
    return dict(sorted(folds.items()))


def apply_folds(rows: list[dict[str, Any]], folds: dict[str, int]) -> None:
    for r in rows:
        if r.get("source") in CORPUS_SOURCES:
            r["fold"] = folds.get(r.get("signer_id") or "")
        else:
            r["fold"] = None


def write_folds(path: Path, folds: dict[str, int], rows: list[dict[str, Any]]) -> None:
    tokens = Counter(
        r["signer_id"] for r in rows if r.get("source") in CORPUS_SOURCES and r.get("signer_id")
    )
    per_fold: dict[str, dict[str, int]] = {
        str(f): {"signers": 0, "tokens": 0} for f in range(N_FOLDS)
    }
    for s, f in folds.items():
        if tokens.get(s):
            per_fold[str(f)]["signers"] += 1
            per_fold[str(f)]["tokens"] += tokens[s]
    write_json(path, {"schema": SCHEMA, "n_folds": N_FOLDS, "signers": folds, "summary": per_fold})
