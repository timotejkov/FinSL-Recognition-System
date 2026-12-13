"""The six phase 0 checks of PRD section 9.3.

Each function takes its inputs and thresholds and returns a :class:`CheckResult`. A check
whose input depends on a person (corpus access, a benchmark on reference hardware, CV
results from training, a roster of test signers) is ``blocked`` while that input is absent,
and is never ``pass`` without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import DataFormatError
from ..io_utils import file_ref, read_json
from ..schemas_api import validation_errors
from .base import CheckResult

# --------------------------------------------------------------------------- data-audit


def check_data_audit(
    audit_path: Path | None,
    min_candidates: int,
    required_audit_thresholds: dict[str, int] | None = None,
) -> CheckResult:
    """Decide the data audit.

    ``required_audit_thresholds`` (``min_tokens``, ``min_signers``) are the configured section
    8.4 thresholds; an audit run with lower ones cannot decide the check, because lowering
    them would inflate the candidate count.
    """
    required = dict(required_audit_thresholds or {})
    thresholds: dict[str, Any] = {"min_candidate_signs": min_candidates}
    thresholds.update({f"audit_{k}": int(v) for k, v in required.items()})
    if audit_path is None or not audit_path.is_file():
        return CheckResult(
            "data-audit",
            "blocked",
            "No audit yet: import the public CFinSL narratives and Signbank data, extract "
            "landmarks and run `finsl audit`.",
            thresholds=thresholds,
            inputs={"audit": file_ref(audit_path)},
            pending_on="CFinSL narratives downloaded from the Language Bank of Finland and imported",
        )
    audit = _load_audit(audit_path)
    n = int(audit["candidate_signs"])
    fps = audit["video"]["fps"]
    model_fps = _model_frame_rate(fps)
    metrics = {
        "candidate_signs": n,
        "tokens_total": audit.get("tokens_total"),
        "corpus_signers": audit["corpus_signers"],
        "fingerspelled_tokens": audit["fingerspelled_tokens"],
        "sign_id_coverage": audit.get("sign_id_coverage"),
        "video_fps": fps,
        "video_resolutions": audit["video"]["resolutions"],
        "camera_views": audit["video"]["camera_views"],
        "videos_probed": audit["video"]["probed"],
        "videos": audit["video"]["videos"],
        "proposed_model_fps": model_fps,
    }
    inputs = {"audit": file_ref(audit_path), "audit_thresholds": audit["thresholds"]}
    weaker = {
        k: {"audit": audit["thresholds"].get(k), "required": int(v)}
        for k, v in required.items()
        if int(audit["thresholds"].get(k, -1)) < int(v)
    }
    if weaker:
        return CheckResult(
            "data-audit",
            "blocked",
            f"The audit used thresholds below the configured ones ({weaker}); its candidate "
            "count cannot decide the check.",
            metrics,
            thresholds,
            inputs,
            pending_on="the audit re-run with the configured thresholds (section 8.4)",
        )
    fallback = int(audit.get("signer_id_session_fallback_tokens") or 0)
    metrics["signer_id_session_fallback_tokens"] = fallback
    if fallback:
        return CheckResult(
            "data-audit",
            "blocked",
            f"{fallback} corpus tokens carry a signer ID derived from the recording session, "
            "not from a corpus signer code; signer counts and signer folds would be wrong.",
            metrics,
            thresholds,
            inputs,
            pending_on="every corpus participant mapped to a corpus signer code (cfinsl.signer_map)",
        )
    if audit["corpus_signers"] == 0:
        return CheckResult(
            "data-audit",
            "blocked",
            "The manifest holds no corpus tokens.",
            metrics,
            thresholds,
            inputs,
            pending_on="CFinSL narratives downloaded from the Language Bank of Finland and imported",
        )
    if n >= min_candidates:
        decision = (
            f"{n} candidate signs meet the section 8.4 thresholds; proceed. "
            f"Model frame rate: {model_fps} fps (lowest corpus frame rate, so no frames are invented)."
            if model_fps
            else f"{n} candidate signs meet the section 8.4 thresholds; proceed. Model frame rate "
            "not set: extract landmarks so the audit can read the corpus frame rates."
        )
        status = "pass" if model_fps else "blocked"
        return CheckResult(
            "data-audit",
            status,
            decision,
            metrics,
            thresholds,
            inputs,
            pending_on=None if status == "pass" else "landmark extraction of the corpus videos",
        )
    return CheckResult(
        "data-audit",
        "fail",
        f"Only {n} candidate signs (< {min_candidates}): add S-pot and Suvi data if permitted "
        "and re-run; if still fewer than the minimum, stop and revise the plan (PRD 9.3).",
        metrics,
        thresholds,
        inputs,
    )


def _model_frame_rate(fps_hist: dict[str, int]) -> float | None:
    rates = sorted(float(k) for k in fps_hist if float(k) > 0)
    return rates[0] if rates else None


def _load_audit(path: Path) -> dict[str, Any]:
    audit = read_json(path)
    errs = validation_errors("finsl.audit/1", audit)
    if errs:
        raise DataFormatError(f"{path}: not a valid finsl.audit/1 report: {errs[:3]}")
    return audit


# --------------------------------------------------------------------- landmark-quality


def check_landmark_quality(
    audit_path: Path | None, min_share: float, min_coverage: float = 0.95
) -> CheckResult:
    """Decide landmark quality from the audit.

    The share only counts when it was measured on at least ``min_coverage`` of the eligible
    lexical tokens; a partial extraction is ``blocked``, never ``pass``.
    """
    thresholds = {"min_hands_detected_share": min_share, "min_landmark_coverage": min_coverage}
    pending = "landmarks extracted from the corpus videos and the audit re-run"
    if audit_path is None or not audit_path.is_file():
        return CheckResult(
            "landmark-quality",
            "blocked",
            "No audit yet.",
            thresholds=thresholds,
            inputs={"audit": file_ref(audit_path)},
            pending_on=pending,
        )
    audit = _load_audit(audit_path)
    h = audit["hands_detected_share"]
    metrics = {
        "hands_detected_share": h["overall"],
        "any_hand_share": h["any_hand"],
        "per_signer": h["per_signer"],
        "tokens_measured": h["tokens_measured"],
        "frames_measured": h["frames_measured"],
        "worst_signer_share": min(h["per_signer"].values()) if h["per_signer"] else None,
        "tokens_eligible": h.get("tokens_eligible"),
        "tokens_without_frames": h.get("tokens_without_frames"),
        "coverage": h.get("coverage"),
    }
    inputs = {"audit": file_ref(audit_path)}
    coverage = h.get("coverage")
    if h["overall"] is not None and (coverage is None or coverage < min_coverage):
        shown = "unknown" if coverage is None else f"{coverage:.1%}"
        return CheckResult(
            "landmark-quality",
            "blocked",
            f"Landmarks cover {shown} of the eligible lexical tokens (< {min_coverage:.0%}); "
            "the share cannot stand for the corpus.",
            metrics,
            thresholds,
            inputs,
            pending_on=pending,
        )
    if h["overall"] is None:
        return CheckResult(
            "landmark-quality",
            "blocked",
            "No token frames with landmarks to measure.",
            metrics,
            thresholds,
            inputs,
            pending_on=pending,
        )
    if h["overall"] >= min_share:
        return CheckResult(
            "landmark-quality",
            "pass",
            f"Signing hands detected in {h['overall']:.1%} of token frames (>= {min_share:.0%}); "
            "corpus tokens are usable.",
            metrics,
            thresholds,
            inputs,
        )
    return CheckResult(
        "landmark-quality",
        "fail",
        f"Signing hands detected in only {h['overall']:.1%} of token frames (< {min_share:.0%}): "
        "test separate hand tracking on cropped video; if that also fails, corpus tokens cannot "
        "be used and the plan is revised (PRD 9.3).",
        metrics,
        thresholds,
        inputs,
    )


# ------------------------------------------------------------------ hardware-benchmark


def check_hardware(
    spec: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    attested: bool,
    min_fps: float,
    max_ms: float,
    evidence: Path | None = None,
) -> CheckResult:
    thresholds = {
        "min_fps": min_fps,
        "max_response_ms_p95": max_ms,
        "min_physical_cores": 4,
        "min_ram_gb": 8,
    }
    if spec is None or bench is None:
        return CheckResult(
            "hardware-benchmark",
            "blocked",
            "Benchmark not run.",
            thresholds=thresholds,
            inputs={"evidence": file_ref(evidence)},
            pending_on="benchmark run on a machine of the minimum hardware class (PRD 7.2)",
        )
    within = spec.get("meets_minimum") is True and attested is True
    metrics = {
        "machine": {**spec, "within_reference_class": within},
        "within_reference_class": within,
        "fps": bench.get("fps_sustained"),
        "latency_p95_ms": bench.get("frame_ms_p95"),
        **bench,
        "response_ms_p95_scope": "landmark stage only; recogniser added in M2",
    }
    inputs = {"evidence": file_ref(evidence), "attested_not_above_minimum_class": attested}
    if spec.get("meets_minimum") is not True:
        return CheckResult(
            "hardware-benchmark",
            "blocked",
            "This machine is below the minimum hardware; its result cannot decide the check.",
            metrics,
            thresholds,
            inputs,
            pending_on="benchmark run on a machine of the minimum hardware class (PRD 7.2)",
        )
    if attested is not True:
        return CheckResult(
            "hardware-benchmark",
            "blocked",
            "The machine meets the minimum, but nobody has attested that it does not exceed the "
            "minimum CPU class; a faster machine would overstate performance.",
            metrics,
            thresholds,
            inputs,
            pending_on="attestation that the benchmark machine does not exceed the minimum CPU class",
        )
    fps, p95 = bench.get("fps_sustained") or 0.0, bench.get("frame_ms_p95") or float("inf")
    if fps >= min_fps and p95 <= max_ms:
        return CheckResult(
            "hardware-benchmark",
            "pass",
            f"Landmark stage sustains {fps} fps (>= {min_fps}) with p95 {p95} ms per frame on the "
            "minimum hardware.",
            metrics,
            thresholds,
            inputs,
        )
    return CheckResult(
        "hardware-benchmark",
        "fail",
        f"Landmark stage reaches {fps} fps, p95 {p95} ms (needs >= {min_fps} fps, <= {max_ms} ms): "
        "use a lighter backend configuration, or raise the minimum hardware (PRD 9.3).",
        metrics,
        thresholds,
        inputs,
    )


# --------------------------------------------------------------------- landmark-compat


def check_landmark_compat(reference: Path | None) -> CheckResult:
    from .compat import compare_with_holistic

    pending = (
        "a landmark file from the pretraining set (Google Isolated Sign Language "
        "Recognition, Kaggle) downloaded"
    )
    if reference is None or not reference.is_file():
        return CheckResult(
            "landmark-compat",
            "blocked",
            "No pretraining landmark file given.",
            inputs={"reference": file_ref(reference)},
            pending_on=pending,
        )
    result = compare_with_holistic(reference)
    inputs = {"reference": file_ref(reference)}
    thresholds = {"required_parts": ["left_hand", "right_hand", "pose_upper_body", "lips"]}
    if result["missing_required"]:
        return CheckResult(
            "landmark-compat",
            "fail",
            "The pretraining landmarks lack parts the FinSL models need: "
            f"{result['missing_required']}. Pretrain on video datasets processed with this "
            "backend (e.g. ASL Citizen) instead.",
            result,
            thresholds,
            inputs,
        )
    return CheckResult(
        "landmark-compat",
        "pass",
        f"Shared landmark subset fixed: {result['subset_size']} points "
        "(FR-PRE-03). Face points beyond the shared mesh (iris) are excluded from pretrained models.",
        result,
        thresholds,
        inputs,
    )


# ---------------------------------------------------------------------------- transfer


def check_transfer(
    results: Path | None,
    min_top5: float,
    min_candidates: int,
    *,
    folds: int = 5,
    min_seeds: int = 3,
) -> CheckResult:
    """Read cross-validation results produced by M1 training code.

    Expected document (``finsl.cv-results/2``)::

        {"schema": "finsl.cv-results/2",
         "runs": [{"vocabulary_size": 30, "pretrained": true, "tokens_per_sign_min": 20,
                   "top5": 0.92, "fold_ids": [0, 1, 2, 3, 4],
                   "top5_folds": [0.93, 0.91, 0.95, 0.90, 0.92], "seeds": 3,
                   "complete": true}, ...]}

    ``top5`` decides. It is class-balanced (each sign's hit rate pooled over the folds,
    averaged over the signs), because the live test set signs every vocabulary sign equally
    often; the token-weighted rate of the corpus, where a few signs make up most tokens,
    would overstate it. ``top5_folds`` shows the spread over signer folds.

    Only complete rows decide: ``complete`` true, one value per signer fold and at least
    ``min_seeds`` seeds. The estimated N of an arm is the largest vocabulary size up to
    which every tested size reaches ``min_top5``, so a lucky large N after failing smaller
    ones does not count.
    """
    thresholds = {
        "min_cv_top5": min_top5,
        "min_vocabulary": min_candidates,
        "folds": folds,
        "min_seeds": min_seeds,
    }
    pending = "cross-validation results from the transfer-learning experiment (finsl.cv-results/2)"
    if results is None or not results.is_file():
        return CheckResult(
            "transfer",
            "blocked",
            "No cross-validation results yet.",
            thresholds=thresholds,
            inputs={"results": file_ref(results)},
            pending_on=pending,
        )
    doc = read_json(results)
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != "finsl.cv-results/2"
        or not isinstance(doc.get("runs"), list)
    ):
        raise DataFormatError(f"{results}: not a finsl.cv-results/2 document")
    if not doc["runs"]:
        raise DataFormatError(f"{results}: finsl.cv-results/2 lists no runs")
    table = []
    incomplete = 0
    for i, run in enumerate(doc["runs"]):
        _check_run(run, f"{results}: runs[{i}]")
        fold_values = [float(x) for x in run["top5_folds"]]
        fold_ids = run["fold_ids"]
        seeds = run.get("seeds")
        if (
            run.get("complete") is not True
            or len(fold_values) != folds
            or sorted(fold_ids) != list(range(folds))
            or not isinstance(seeds, int)
            or seeds < min_seeds
        ):
            incomplete += 1
            continue
        table.append(
            {
                "vocabulary_size": int(run["vocabulary_size"]),
                "pretrained": bool(run["pretrained"]),
                "top5": float(run["top5"]),
                "top5_fold_min": round(min(fold_values), 4),
                "top5_fold_sd": _sd(fold_values),
                "top5_micro": run.get("top5_micro"),
                "top5_prior_micro": run.get("top5_prior_micro"),
                "tokens_per_sign_min": run.get("tokens_per_sign_min"),
                "by_fold": dict(zip(fold_ids, fold_values, strict=True)),
            }
        )
    inputs = {"results": file_ref(results)}
    if not table:
        return CheckResult(
            "transfer",
            "blocked",
            f"The results hold no complete experiment ({folds} signer folds, >= {min_seeds} "
            f"seeds); {incomplete} incomplete rows were not used.",
            {"incomplete_rows": incomplete},
            thresholds,
            inputs,
            pending_on=pending,
        )

    def best_n(pretrained: bool) -> int | None:
        rows = sorted(
            (r for r in table if r["pretrained"] == pretrained),
            key=lambda r: r["vocabulary_size"],
        )
        n = None
        for r in rows:
            if r["top5"] < min_top5:
                break
            n = r["vocabulary_size"]
        return n

    n_pre, n_scratch = best_n(True), best_n(False)
    # Effect of pretraining at the same N. Both arms are tested on the same signer folds,
    # so the per-fold differences are paired by fold ID.
    by_key: dict[tuple[bool, int], dict[str, Any]] = {}
    for r in table:
        key = (r["pretrained"], r["vocabulary_size"])
        if key in by_key:
            raise DataFormatError(f"{results}: two complete rows for {key} (pretrained, N)")
        by_key[key] = r
    pretraining_effect = []
    for (pre, size), with_pre in sorted(by_key.items()):
        without = by_key.get((False, size))
        if pre and without is not None:
            d = [
                with_pre["by_fold"][f] - without["by_fold"][f] for f in sorted(with_pre["by_fold"])
            ]
            pretraining_effect.append(
                {
                    "vocabulary_size": size,
                    "top5_difference": round(with_pre["top5"] - without["top5"], 4),
                    "fold_difference_min": round(min(d), 4),
                    "fold_difference_max": round(max(d), 4),
                    "fold_difference_sd": _sd(d),
                    "folds_improved": sum(x > 0 for x in d),
                }
            )
    for r in table:
        del r["by_fold"]
    metrics = {
        "runs": sorted(table, key=lambda r: (not r["pretrained"], r["vocabulary_size"])),
        "pretraining_effect": pretraining_effect,
        "estimated_n_pretrained": n_pre,
        "estimated_n_without_pretraining": n_scratch,
        "incomplete_rows": incomplete,
    }
    n = max(x for x in (n_pre, n_scratch, 0) if x is not None)
    if n >= min_candidates:
        return CheckResult(
            "transfer",
            "pass",
            f"Cross-validated top-5 >= {min_top5:.0%} at every N up to {n}; start the "
            "vocabulary rule (PRD 7.1) from this N.",
            metrics,
            thresholds,
            inputs,
        )
    return CheckResult(
        "transfer",
        "fail",
        f"Cross-validated top-5 reaches {min_top5:.0%} only up to N = {n} (< {min_candidates}): "
        "revise the section 8.4 thresholds and data plan before M1.",
        metrics,
        thresholds,
        inputs,
    )


def _sd(values: list[float]) -> float | None:
    """Sample standard deviation (n - 1), rounded; None for fewer than two values."""
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    return round((sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5, 4)


def _check_run(run: Any, where: str) -> None:
    if not isinstance(run, dict):
        raise DataFormatError(f"{where}: not an object")
    v = run.get("vocabulary_size")
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise DataFormatError(f"{where}: vocabulary_size must be a positive integer")
    if not isinstance(run.get("pretrained"), bool):
        raise DataFormatError(f"{where}: pretrained must be true or false")
    top5 = run.get("top5")
    if not isinstance(top5, (int, float)) or isinstance(top5, bool) or not 0.0 <= top5 <= 1.0:
        raise DataFormatError(f"{where}: top5 must be a share in [0, 1]")
    folds = run.get("top5_folds")
    if (
        not isinstance(folds, list)
        or not folds
        or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0
            for x in folds
        )
    ):
        raise DataFormatError(f"{where}: top5_folds must be a non-empty list of shares in [0, 1]")
    ids = run.get("fold_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != len(folds)
        or len(set(ids)) != len(ids)
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in ids)
    ):
        raise DataFormatError(
            f"{where}: fold_ids must list one distinct integer per value of top5_folds"
        )


# ------------------------------------------------------------------------ test-signers


def check_test_signers(roster: Path | None, min_signers: int) -> CheckResult:
    """Roster format (``finsl.test-signers/1``), pseudonymous IDs only::

    {"schema": "finsl.test-signers/1",
     "signers": [{"id": "T01", "fluent": true, "consent": true, "in_training_data": false}]}
    """
    thresholds = {"min_test_signers": min_signers}
    pending = f"at least {min_signers} fluent FinSL signers, absent from all training data, agreed in writing to record the live test set"
    if roster is None or not roster.is_file():
        return CheckResult(
            "test-signers",
            "blocked",
            "No roster of test signers.",
            thresholds=thresholds,
            inputs={"roster": file_ref(roster)},
            pending_on=pending,
        )
    doc = read_json(roster)
    if (
        not isinstance(doc, dict)
        or doc.get("schema", "finsl.test-signers/1") != "finsl.test-signers/1"
        or not isinstance(doc.get("signers"), list)
    ):
        raise DataFormatError(f"{roster}: not a finsl.test-signers/1 document")
    signers = doc["signers"]

    def in_training(s: dict[str, Any]) -> Any:
        return s.get("in_training_data", s.get("in_training"))

    eligible = [
        s
        for s in signers
        if s.get("fluent") is True and s.get("consent") is True and in_training(s) is False
    ]
    metrics = {"listed": len(signers), "eligible": len(eligible)}
    inputs = {"roster": file_ref(roster)}
    if len(eligible) >= min_signers:
        return CheckResult(
            "test-signers",
            "pass",
            f"{len(eligible)} eligible test signers; the live test set can be recorded.",
            metrics,
            thresholds,
            inputs,
        )
    return CheckResult(
        "test-signers",
        "blocked",
        f"Only {len(eligible)} eligible test signers (< {min_signers}): the release waits (PRD 9.3).",
        metrics,
        thresholds,
        inputs,
        pending_on=pending,
    )
