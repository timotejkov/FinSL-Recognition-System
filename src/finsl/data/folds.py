"""Cross-validation folds by recording group (PRD section 8.6).

All tokens of a signer are in one fold, and so are all signers who were recorded together:
signers who share an annotation file (the two partners of a CFinSL narrative pair retell the
same stories to each other) form one group, and ``links`` joins further signers that may be
the same person under two IDs. Otherwise a test signer's partner, signing the same content
in the same session, would be in the training folds.

Assignment is deterministic and greedy: groups are taken in order of token count (largest
first, ties by their first signer ID) and each goes to the fold with the fewest tokens so far
(ties to the lowest fold number). Signers already listed in an existing ``folds.json`` keep
their fold, even while they are absent from the manifest (for example during a re-import of
one part), so adding data never moves a signer between folds; a new signer joins the fold of
its group. An existing assignment that splits a group is refused: re-import with
``--reassign-folds``, or run ``finsl folds assign`` on a complete manifest. A signer kept
from ``folds.json`` while absent from the manifest keeps its fold if it returns.
"""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path
from typing import Any

from ..errors import DataFormatError
from ..io_utils import read_json, write_json
from .manifest import CORPUS_SOURCES

N_FOLDS = 5
SCHEMA = "finsl.folds/2"
READ_SCHEMAS = ("finsl.folds/1", SCHEMA)


def _read(path: Path) -> dict[str, Any]:
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("schema") not in READ_SCHEMAS:
        raise DataFormatError(f"{path}: not a {' or '.join(READ_SCHEMAS)} document")
    return doc


def load_folds(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    folds = _read(path).get("signers", {})
    if not all(isinstance(v, int) and 0 <= v < N_FOLDS for v in folds.values()):
        raise DataFormatError(f"{path}: fold numbers must be integers 0..{N_FOLDS - 1}")
    return dict(folds)


def load_links(path: Path) -> list[list[str]]:
    """Signer links recorded with the folds, so re-imports keep honouring them."""
    if not path.is_file():
        return []
    links = _read(path).get("links") or []
    if not all(isinstance(g, list) and all(isinstance(x, str) for x in g) for g in links):
        raise DataFormatError(f"{path}: links must be lists of signer IDs")
    return [list(g) for g in links]


def signer_groups(
    rows: list[dict[str, Any]], links: list[list[str]] | None = None
) -> list[list[str]]:
    """Corpus signers grouped by shared annotation file and by ``links``, each sorted."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_recording: dict[str, str] = {}
    for r in rows:
        s = r.get("signer_id")
        if r.get("source") not in CORPUS_SOURCES or not s:
            continue
        find(s)
        rec = r.get("eaf_path")
        if rec:
            key = f"{r['source']}:{rec}"
            if key in by_recording:
                union(by_recording[key], s)
            else:
                by_recording[key] = s
    for group in links or []:
        # Links to signers without corpus rows are ignored rather than adding empty entries.
        present = [s for s in group if s in parent]
        for a, b in itertools.pairwise(present):
            union(a, b)
    out: dict[str, list[str]] = {}
    for s in list(parent):
        out.setdefault(find(s), []).append(s)
    return sorted(sorted(g) for g in out.values())


def assign_folds(
    rows: list[dict[str, Any]],
    existing: dict[str, int] | None = None,
    n_folds: int = N_FOLDS,
    links: list[list[str]] | None = None,
) -> dict[str, int]:
    tokens = Counter(
        r["signer_id"] for r in rows if r.get("source") in CORPUS_SOURCES and r.get("signer_id")
    )
    folds = dict(existing or {})
    load = [0] * n_folds
    for s, f in folds.items():
        load[f] += tokens.get(s, 0)
    todo = []
    for group in signer_groups(rows, links):
        placed = {folds[s] for s in group if s in folds}
        if len(placed) > 1:
            raise DataFormatError(
                f"existing folds split signers recorded together or linked: {group} are in "
                f"folds {sorted(placed)}; re-import with --reassign-folds (or run "
                "`finsl folds assign` once the manifest holds every source)"
            )
        new = [s for s in group if s not in folds]
        if not new:
            continue
        if placed:
            f = placed.pop()
            for s in new:
                folds[s] = f
                load[f] += tokens.get(s, 0)
        else:
            todo.append(new)
    for group in sorted(todo, key=lambda g: (-sum(tokens.get(s, 0) for s in g), g[0])):
        f = min(range(n_folds), key=lambda i: (load[i], i))
        for s in group:
            folds[s] = f
            load[f] += tokens.get(s, 0)
    return dict(sorted(folds.items()))


def apply_folds(rows: list[dict[str, Any]], folds: dict[str, int]) -> None:
    for r in rows:
        if r.get("source") in CORPUS_SOURCES:
            r["fold"] = folds.get(r.get("signer_id") or "")
        else:
            r["fold"] = None


def write_folds(
    path: Path,
    folds: dict[str, int],
    rows: list[dict[str, Any]],
    links: list[list[str]] | None = None,
) -> None:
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
    all_groups = signer_groups(rows, links)
    groups = [g for g in all_groups if len(g) > 1]
    total = sum(tokens.values())
    largest = max(all_groups, key=lambda g: sum(tokens.get(s, 0) for s in g), default=[])
    write_json(
        path,
        {
            "schema": SCHEMA,
            "n_folds": N_FOLDS,
            "grouping": "signers sharing an annotation file, plus links, share a fold",
            "links": [sorted(g) for g in links or []],
            "groups": groups,
            "signers": folds,
            "summary": per_fold,
            "largest_group": {
                "signers": largest,
                "token_share": round(sum(tokens.get(s, 0) for s in largest) / total, 4)
                if total
                else 0.0,
            },
        },
    )


def balance_warning(rows: list[dict[str, Any]], folds: dict[str, int]) -> str | None:
    """A message when one fold holds more than twice its fair share of corpus tokens."""
    tokens = Counter(
        r["signer_id"] for r in rows if r.get("source") in CORPUS_SOURCES and r.get("signer_id")
    )
    total = sum(tokens.values())
    if not total:
        return None
    load: Counter[int] = Counter()
    for s, n in tokens.items():
        if s in folds:
            load[folds[s]] += n
    worst = max(load.values(), default=0) / total
    if worst > 2.0 / N_FOLDS:
        return (
            f"one fold holds {worst:.0%} of the corpus tokens (fair share {1 / N_FOLDS:.0%}); "
            "large recording groups or links unbalance the folds"
        )
    return None
