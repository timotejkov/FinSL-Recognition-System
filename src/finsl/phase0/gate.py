"""The M0 gate.

M0 passes when the four data and platform checks pass and there are at least 30 candidate
signs. The transfer-learning check decides M1 and the test-signer check decides M2: the gate
report lists their status, but they neither block nor fail M0.

A deciding report whose recorded thresholds are weaker than the configured ones (for
example a landmark-quality check run with ``--threshold 0.1``) cannot decide the gate: it
counts as ``blocked`` until the check is re-run with the configured thresholds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import __version__
from ..io_utils import read_json, utc_now
from ..schemas_api import validation_errors
from .base import CHECK_NAMES

M0_GATING_CHECKS = ("data-audit", "landmark-quality", "hardware-benchmark", "landmark-compat")

# Threshold keys a deciding report records, and the direction that makes a value stricter.
_AT_LEAST, _AT_MOST = 1, -1
THRESHOLD_RULES: dict[str, dict[str, int]] = {
    "data-audit": {
        "min_candidate_signs": _AT_LEAST,
        "audit_min_tokens": _AT_LEAST,
        "audit_min_signers": _AT_LEAST,
    },
    "landmark-quality": {"min_hands_detected_share": _AT_LEAST, "min_landmark_coverage": _AT_LEAST},
    "hardware-benchmark": {"min_fps": _AT_LEAST, "max_response_ms_p95": _AT_MOST},
}


def required_thresholds(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The configured thresholds each deciding report must meet, from a loaded config."""
    k, a = cfg["checks"], cfg["audit"]
    return {
        "data-audit": {
            "min_candidate_signs": k["min_candidate_signs"],
            "audit_min_tokens": a["min_tokens"],
            "audit_min_signers": a["min_signers"],
        },
        "landmark-quality": {
            "min_hands_detected_share": k["min_hands_detected_share"],
            "min_landmark_coverage": k["min_landmark_coverage"],
        },
        "hardware-benchmark": {
            "min_fps": k["min_fps"],
            "max_response_ms_p95": k["max_response_ms_p95"],
        },
    }


def weaker_thresholds(
    name: str, doc: dict[str, Any], required: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Thresholds of a report that are weaker than required (empty when none are)."""
    got = doc.get("thresholds") or {}
    if name == "data-audit":
        audit_t = (doc.get("inputs") or {}).get("audit_thresholds") or {}
        got = {**{f"audit_{k}": v for k, v in audit_t.items()}, **got}
    out: dict[str, Any] = {}
    for key, want in required.get(name, {}).items():
        if key not in got or got[key] is None:
            continue
        try:
            value = float(got[key])
        except (TypeError, ValueError):
            out[key] = {"report": got[key], "required": want}
            continue
        if (value - float(want)) * THRESHOLD_RULES[name][key] < 0:
            out[key] = {"report": got[key], "required": want}
    return out


def gate_m0(
    reports_dir: Path,
    min_candidates: int,
    required: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    checks: dict[str, str] = {}
    pending: list[str] = []
    candidates: int | None = None
    for name in CHECK_NAMES:
        gating = name in M0_GATING_CHECKS
        path = reports_dir / f"{name}.json"
        reason: str | None = None
        if not path.is_file():
            checks[name] = "blocked"
            reason = f"{name}: report not produced (run `finsl check {name}`)"
        else:
            doc = read_json(path)
            errs = validation_errors("finsl.check/1", doc)
            if errs or doc.get("check") != name:
                checks[name] = "blocked"
                reason = f"{name}: report is invalid ({'; '.join(errs[:2]) or 'wrong check name'})"
            elif gating and (weak := weaker_thresholds(name, doc, required or {})):
                checks[name] = "blocked"
                reason = (
                    f"{name}: report used thresholds weaker than configured {weak}; "
                    f"re-run `finsl check {name}` with the configured thresholds"
                )
            else:
                checks[name] = doc["status"]
                if doc["status"] == "blocked":
                    reason = f"{name}: {doc['pending_on']}"
                if name == "data-audit":
                    candidates = doc.get("metrics", {}).get("candidate_signs")
        if reason and gating:
            pending.append(reason)
    gating_status = [checks[n] for n in M0_GATING_CHECKS]
    if "fail" in gating_status:
        status = "fail"
    elif "blocked" in gating_status:
        status = "blocked"
    elif candidates is None or candidates < min_candidates:
        status = "fail"
    else:
        status = "pass"
    return {
        "schema": "finsl.gate/1",
        "gate": "m0",
        "status": status,
        "checks": checks,
        "gating_checks": list(M0_GATING_CHECKS),
        "candidate_signs": candidates,
        "min_candidate_signs": min_candidates,
        "pending_on": pending,
        "code_version": __version__,
        "generated_at": utc_now(),
    }
