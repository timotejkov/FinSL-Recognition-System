"""Data audit (FR-DAT-03).

Reports, from the manifest and the landmark cache:

* tokens and signers per sign, and the ranked candidate signs (section 8.4: lexical signs
  with at least ``min_tokens`` corpus tokens from at least ``min_signers`` signers);
* tokens per category, including fingerspelled tokens;
* frame rate, resolution and camera view of the corpus videos;
* the share of token frames in which the annotated (signing) hands were detected, overall
  and per signer (input to the landmark-quality check);
* the size of the landmark cache.

Only corpus tokens count towards candidates; dictionary clips are reported per sign but do
not make a sign a candidate, because they are training-only citation forms.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .data.manifest import CORPUS_SOURCES, DICTIONARY_SOURCES
from .errors import FinslError
from .io_utils import file_ref, utc_now
from .landmarks.format import LandmarkSequence

_HANDS = {"right": ("right_hand",), "left": ("left_hand",), "both": ("right_hand", "left_hand")}


def sign_key(row: dict[str, Any]) -> str:
    return row["sign_id"] or f"gloss:{row['gloss']}"


CacheIndex = dict[tuple[str, tuple[float, ...] | None], Path]


def index_cache(
    cache_dir: Path | None, backend_name: str | None = None
) -> tuple[CacheIndex, str | None, list[str]]:
    """Map (video_sha256, crop) to a cache entry, for one backend name and version.

    Returns the index, the backend version it holds, and the other versions found. When the
    cache holds entries from several backend versions, the version with the most entries is
    used, so a partial re-extraction does not mix versions in one audit; the audit lists the
    versions it left out.
    """
    if cache_dir is None or not cache_dir.is_dir():
        return {}, None, []
    by_version: dict[str, dict[tuple[str, tuple[float, ...] | None], Path]] = defaultdict(dict)
    for meta_path in sorted(cache_dir.glob("*/*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        b = meta.get("backend") or {}
        if backend_name and b.get("name") != backend_name:
            continue
        crop = tuple(meta["crop"]) if meta.get("crop") else None
        npz = meta_path.with_suffix(".npz")
        if npz.is_file() and meta.get("video_sha256"):
            ver = (
                f"{b.get('name')}@{b.get('version')}#{json.dumps(b.get('config'), sort_keys=True)}"
            )
            by_version[ver][(meta["video_sha256"], crop)] = npz
    if not by_version:
        return {}, None, []
    best = max(sorted(by_version), key=lambda v: len(by_version[v]))
    return by_version[best], best, sorted(v for v in by_version if v != best)


def run_audit(
    rows: list[dict[str, Any]],
    *,
    cache_dir: Path | None,
    min_tokens: int,
    min_signers: int,
    manifest_path: Path | None = None,
    backend_name: str | None = None,
    video_resolver: Callable[[dict[str, Any]], Path | None] | None = None,
) -> dict[str, Any]:
    corpus = [r for r in rows if r["source"] in CORPUS_SOURCES]
    dictionary = [r for r in rows if r["source"] in DICTIONARY_SOURCES]

    tokens: Counter[str] = Counter()
    signers: dict[str, set[str]] = defaultdict(set)
    gloss_of: dict[str, str] = {}
    sign_id_of: dict[str, str | None] = {}
    lexical = [r for r in corpus if r["category"] == "lexical"]
    for r in lexical:
        k = sign_key(r)
        tokens[k] += 1
        if r.get("signer_id"):
            signers[k].add(r["signer_id"])
        gloss_of.setdefault(k, r["gloss"])
        sign_id_of.setdefault(k, r["sign_id"])
    dict_clips: Counter[str] = Counter()
    for r in dictionary:
        k = sign_key(r)
        dict_clips[k] += 1
        gloss_of.setdefault(k, r["gloss"])
        sign_id_of.setdefault(k, r["sign_id"])

    keys = sorted(set(tokens) | set(dict_clips), key=lambda k: (-tokens[k], -len(signers[k]), k))
    signs: list[dict[str, Any]] = [
        {
            "key": k,
            "sign_id": sign_id_of.get(k),
            "gloss": gloss_of.get(k, ""),
            "tokens": tokens[k],
            "signers": len(signers[k]),
            "dictionary_clips": dict_clips[k],
        }
        for k in keys
    ]
    candidates = [
        {
            "rank": i,
            "key": s["key"],
            "sign_id": s["sign_id"],
            "gloss": s["gloss"],
            "tokens": s["tokens"],
            "signers": s["signers"],
        }
        for i, s in enumerate(
            (s for s in signs if s["tokens"] >= min_tokens and s["signers"] >= min_signers), 1
        )
    ]

    # Videos: properties from cache metadata, which records them at extraction time.
    cache_idx, cache_version, other_versions = index_cache(cache_dir, backend_name)
    units: dict[tuple[str, tuple[float, ...] | None], str] = {}
    for r in corpus:
        if r.get("video_sha256"):
            units[(r["video_sha256"], tuple(r["crop"]) if r.get("crop") else None)] = r.get(
                "camera_view", "unknown"
            )
    videos = {sha for sha, _ in units}
    fps: Counter[str] = Counter()
    res: Counter[str] = Counter()
    probed: set[str] = set()
    for (sha, _crop), path in cache_idx.items():
        if sha in videos and sha not in probed:
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            _count_video(meta.get("video", {}), fps, res)
            probed.add(sha)
    # Videos without landmarks yet: read their properties from the file itself.
    if video_resolver is not None:
        for r in corpus:
            vsha = r.get("video_sha256")
            if not vsha or vsha in probed:
                continue
            vpath = video_resolver(r)
            if vpath is None or not vpath.is_file():
                continue
            try:
                from .landmarks.video import probe

                _count_video(probe(vpath).as_dict(), fps, res)
                probed.add(vsha)
            except FinslError:
                continue
    views = Counter(units.values())

    hands = _hands_detected(corpus, cache_idx)
    cache_bytes = 0
    for p in set(cache_idx.values()):
        cache_bytes += p.stat().st_size + p.with_suffix(".json").stat().st_size

    lex_with_id = sum(1 for r in lexical if r["sign_id"])
    return {
        "schema": "finsl.audit/1",
        "thresholds": {"min_tokens": int(min_tokens), "min_signers": int(min_signers)},
        "signs": signs,
        "candidates": candidates,
        "candidate_signs": len(candidates),
        "tokens_by_category": dict(sorted(Counter(r["category"] for r in corpus).items())),
        "tokens_total": len(corpus),
        "fingerspelled_tokens": sum(1 for r in corpus if r["category"] == "fingerspelling"),
        "uncertain_tokens": sum(1 for r in corpus if r.get("uncertain")),
        "corpus_signers": len({r["signer_id"] for r in corpus if r.get("signer_id")}),
        "signer_id_session_fallback_tokens": sum(
            1 for r in corpus if r.get("signer_id_source") == "session"
        ),
        "dictionary_clips": len(dictionary),
        "sign_id_coverage": round(lex_with_id / len(lexical), 4) if lexical else None,
        "video": {
            "videos": len(videos),
            "probed": len(probed),
            "fps": dict(sorted(fps.items())),
            "resolutions": dict(sorted(res.items())),
            "camera_views": dict(sorted(views.items())),
        },
        "hands_detected_share": hands,
        "cache_bytes": int(cache_bytes),
        "inputs": {
            "manifest": file_ref(manifest_path),
            "cache_dir": str(cache_dir) if cache_dir else None,
            "landmark_backend": cache_version,
            "landmark_backends_ignored": other_versions,
        },
        "code_version": __version__,
        "generated_at": utc_now(),
    }


def _count_video(meta: dict[str, Any], fps: Counter[str], res: Counter[str]) -> None:
    fps[f"{float(meta.get('fps', 0)):.3f}".rstrip("0").rstrip(".")] += 1
    res[f"{meta.get('width')}x{meta.get('height')}"] += 1


def _hands_detected(
    corpus: list[dict[str, Any]], cache_idx: dict[tuple[str, tuple[float, ...] | None], Path]
) -> dict[str, Any]:
    """Share of lexical-token frames in which every annotated hand was detected.

    Only lexical tokens whose annotation names the active hand(s) are eligible. ``coverage``
    is the share of eligible tokens that were measured; tokens without a cache entry or with
    no frame inside their interval lower it, so a partial extraction cannot pass as a
    corpus-wide measurement. ``overall`` counts a frame when all hands named by the token's annotation are present;
    ``any_hand`` counts a frame when at least one hand is present. A large gap between the
    two points to left/right confusion rather than tracking failure.
    """
    per_signer_hit: Counter[str] = Counter()
    per_signer_n: Counter[str] = Counter()
    hit = anyhit = n = tok = eligible = no_frames = 0
    loaded: dict[Path, LandmarkSequence] = {}
    by_unit: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for r in corpus:
        if r["category"] != "lexical" or r.get("hands") not in _HANDS:
            continue
        eligible += 1
        if not r.get("video_sha256"):
            continue
        p = cache_idx.get((r["video_sha256"], tuple(r["crop"]) if r.get("crop") else None))
        if p is not None:
            by_unit[p].append(r)
    for p in sorted(by_unit):
        seq = loaded.setdefault(p, LandmarkSequence.load(p))
        present = {h: seq.present(h) for h in ("left_hand", "right_hand")}
        any_present = present["left_hand"] | present["right_hand"]
        for r in by_unit[p]:
            lo = int(np.searchsorted(seq.t_ms, r["start_ms"], side="left"))
            hi = (
                seq.n_frames
                if r["end_ms"] is None
                else int(np.searchsorted(seq.t_ms, r["end_ms"], side="left"))
            )
            if hi <= lo:
                no_frames += 1
                continue
            need = np.ones(hi - lo, dtype=bool)
            for h in _HANDS[r["hands"]]:
                need &= present[h][lo:hi]
            k = int(need.sum())
            hit += k
            anyhit += int(any_present[lo:hi].sum())
            n += hi - lo
            tok += 1
            s = r.get("signer_id") or "unknown"
            per_signer_hit[s] += k
            per_signer_n[s] += hi - lo
        loaded.pop(p, None)  # keep memory flat on large corpora
    return {
        "overall": round(hit / n, 4) if n else None,
        "any_hand": round(anyhit / n, 4) if n else None,
        "per_signer": {
            s: round(per_signer_hit[s] / per_signer_n[s], 4) for s in sorted(per_signer_n)
        },
        "tokens_measured": tok,
        "frames_measured": n,
        "tokens_eligible": eligible,
        "tokens_without_frames": no_frames,
        "coverage": round(tok / eligible, 4) if eligible else None,
    }
