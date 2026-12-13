"""Steps for the M0 gate: aggregation on crafted reports, and evidence on the real data root."""

from __future__ import annotations

import json
import subprocess
from datetime import date, datetime
from pathlib import Path

from pytest_bdd import given, parsers, then, when

from ..finsl_cli import CHECK_NAMES, EXIT_MISSING_INPUT, report_path
from ..builders import sha256_file
from .audit_steps import run_audit
from .common import load_json, validate, validate_package
from .import_steps import manifest_rows


REPO = Path(__file__).resolve().parents[3]


def write_report(ctx: dict, check: str, status: str, candidates: int | None = None) -> None:
    body = {
        "schema": "finsl.check/1",
        "check": check,
        "status": status,
        "decision": "proceed" if status == "pass" else f"synthetic {status} for {check}",
        "pending_on": "synthetic pending input" if status == "blocked" else None,
        "metrics": {} if candidates is None else {"candidate_signs": candidates},
        "thresholds": {},
        "inputs": {},
        "code_version": "test",
        "generated_at": "2026-01-01T00:00:00Z",
    }
    validate("check", body)
    validate_package("check", body)
    path = report_path(ctx["reports"], check)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def gate(ctx: dict) -> dict:
    return load_json(ctx["gate_path"])


def parse_when(value: object, what: str = "date") -> datetime:
    assert value, f"the evidence records no {what}"
    text = str(value).replace("Z", "+00:00")
    try:
        d = datetime.fromisoformat(text)
    except ValueError:
        d = datetime.combine(date.fromisoformat(text[:10]), datetime.min.time())
    return d.replace(tzinfo=None)


# --------------------------------------------------------------------------- aggregation


@given(parsers.parse('check reports in which every check has status "pass" and {n:d} candidate signs'))
def all_checks_pass(ctx: dict, n: int) -> None:
    ctx["candidates"] = n
    for check in CHECK_NAMES:
        write_report(ctx, check, "pass", n if check == "data-audit" else None)


@given(parsers.parse('the "{check}" check has status "{status}"'))
def check_has_status(ctx: dict, check: str, status: str) -> None:
    write_report(ctx, check, status, ctx["candidates"] if check == "data-audit" else None)


@given(parsers.parse('the "{check}" report is missing'))
def report_missing(ctx: dict, check: str) -> None:
    report_path(ctx["reports"], check).unlink()


@given(parsers.parse('a recorded waiver for the "{check}" check while it is blocked'))
def waiver_for(ctx: dict, check: str) -> None:
    path = ctx["tmp"] / f"waiver-{check}.json"
    path.write_text(
        json.dumps(
            {
                "schema": "finsl.waiver/1",
                "gate": "m0",
                "check": check,
                "pending_on": "synthetic pending input",
                "decided_by": "maintainer",
                "decided_at": "2026-01-01",
                "reason": "synthetic interim evidence",
                "follow_up": "synthetic follow-up",
            }
        ),
        encoding="utf-8",
    )
    ctx.setdefault("waivers", []).append(path)


@when("I evaluate the M0 gate")
def evaluate_gate(ctx: dict, finsl) -> None:
    ctx["gate_path"] = ctx["tmp"] / "gate.json"
    result = finsl.gate(ctx["reports"], ctx["gate_path"], ctx.get("waivers"))
    ctx["results"].append(result)
    assert ctx["gate_path"].exists(), result.describe()


@then("the gate matches the gate contract")
def gate_contract(ctx: dict) -> None:
    validate("gate", gate(ctx))


@then(parsers.re(r'the gate status is "(?P<status>pass|fail|blocked)"'))
def gate_status(ctx: dict, status: str) -> None:
    g = gate(ctx)
    assert g["status"] == status, g


@then('the gate status is not "pass"')
def gate_status_not(ctx: dict) -> None:
    assert gate(ctx)["status"] != "pass"
    assert ctx["results"][-1].code != 0


@then(parsers.parse('the gate reports the "{check}" check as "{status}"'))
def gate_reports_check(ctx: dict, check: str, status: str) -> None:
    assert gate(ctx)["checks"].get(check) == status, gate(ctx)


@then(parsers.parse('the gate lists the waiver for the "{check}" check'))
def gate_lists_waiver(ctx: dict, check: str) -> None:
    assert [w["check"] for w in gate(ctx).get("waived", [])] == [check], gate(ctx)


@then(parsers.parse('the gate lists the waiver for the "{check}" check as not applied'))
def gate_lists_unapplied(ctx: dict, check: str) -> None:
    assert [w["check"] for w in gate(ctx).get("unapplied_waivers", [])] == [check], gate(ctx)


@then(parsers.parse("the gate reports {n:d} candidate signs"))
def gate_candidates(ctx: dict, n: int) -> None:
    assert gate(ctx)["candidate_signs"] == n


@then(parsers.parse("the gate reports at least {n:d} candidate signs"))
def gate_candidates_at_least(ctx: dict, n: int) -> None:
    assert (gate(ctx)["candidate_signs"] or 0) >= n, gate(ctx)


# --------------------------------------------------------------------------- real data root


@given("the M0 data root")
def m0_data_root(ctx: dict, gate_root: Path) -> None:
    ctx.update(
        root=gate_root,
        manifest=gate_root / "manifest.jsonl",
        reports=gate_root / "reports",
        evidence=gate_root / "evidence",
        cache=gate_root / "cache",
    )


@when("I evaluate the M0 gate from the stored check reports")
def evaluate_stored_gate(ctx: dict, finsl) -> None:
    evaluate_gate(ctx, finsl)


def manifest_digest(report: dict, reports: Path, depth: int = 0) -> str | None:
    """Return the manifest SHA-256 a report was produced from.

    A report may record it directly (inputs.manifest_sha256 or
    inputs.manifest.sha256), or through the audit it read
    (inputs.audit.path), whose inputs.manifest.sha256 names the manifest.
    The audit link counts only if the audit file still has the digest the
    report recorded for it.
    """
    inputs = report.get("inputs") or {}
    if inputs.get("manifest_sha256"):
        return inputs["manifest_sha256"]
    manifest = inputs.get("manifest")
    if isinstance(manifest, dict) and manifest.get("sha256"):
        return manifest["sha256"]
    audit = inputs.get("audit")
    if isinstance(audit, dict) and audit.get("path") and depth < 2:
        audit_path = Path(audit["path"])
        if not audit_path.is_absolute():
            audit_path = reports / audit_path.name
        assert audit_path.exists(), f"audit {audit_path} named by a check report is missing"
        if audit.get("sha256"):
            assert sha256_file(audit_path) == audit["sha256"], f"{audit_path} changed after the check ran"
        return manifest_digest(load_json(audit_path), reports, depth + 1)
    return None


@then("every stored check report that names a manifest refers to the current manifest")
def reports_current(ctx: dict) -> None:
    current = sha256_file(ctx["manifest"])
    named = 0
    for check in CHECK_NAMES:
        path = report_path(ctx["reports"], check)
        if not path.exists():
            continue
        digest = manifest_digest(load_json(path), ctx["reports"])
        if digest:
            named += 1
            assert digest == current, f"{check} was produced from another manifest"
    assert named, "no check report records the manifest it was produced from"


@then("the stored audit lists the same candidate signs as a fresh audit of the current manifest")
def audit_reproduces(ctx: dict, finsl) -> None:
    stored = load_json(ctx["reports"] / "audit.json")
    fresh_ctx = dict(ctx, reports=ctx["tmp"] / "fresh")
    run_audit(fresh_ctx, finsl)
    fresh = load_json(fresh_ctx["audit_path"])
    assert [c["gloss"] for c in stored["candidates"]] == [c["gloss"] for c in fresh["candidates"]]


@then("the evidence names the published privacy notice and the date it was published")
def privacy_notice_named(ctx: dict) -> None:
    notice = load_json(ctx["evidence"] / "privacy_notice.json")
    assert str(notice.get("url", "")).startswith("https://"), notice
    parse_when(notice.get("published_at"), "privacy notice publication date")


@then("the privacy notice was published before the first corpus import")
def privacy_before_import(ctx: dict) -> None:
    published = parse_when(load_json(ctx["evidence"] / "privacy_notice.json").get("published_at"), "privacy notice publication date")
    report = load_json(ctx["root"] / "import_report.json")
    started = report.get("started_at") or report.get("first_import_at") or report.get("generated_at")
    assert started, "import_report.json records no import time"
    assert published <= parse_when(started), f"privacy notice {published} after corpus import {started}"


@then(parsers.parse('every corpus row has licence "{licence}"'))
def corpus_licence(ctx: dict, licence: str) -> None:
    bad = {r["licence"] for r in manifest_rows(ctx) if r["source"].startswith("cfinsl") and r["licence"] != licence}
    assert not bad, f"corpus rows under other licences (restricted material?): {bad}"


@then(parsers.parse('no row comes from a source other than "{sources}"'))
def sources_allowed(ctx: dict, sources: str) -> None:
    allowed = {s.strip() for s in sources.split(",")}
    assert {r["source"] for r in manifest_rows(ctx)} <= allowed


@then('"suvi" or "spot" rows are present only if the evidence records permission')
def restricted_only_with_permission(ctx: dict) -> None:
    present = {r["source"] for r in manifest_rows(ctx)} & {"suvi", "spot"}
    if not present:
        return
    access = load_json(ctx["evidence"] / "access.json")
    for s in present:
        assert access.get(f"{s}_permission") is True, f"{s} rows without recorded permission"


@then("the data root is outside the repository or ignored by git")
def data_root_private(ctx: dict) -> None:
    root = Path(ctx["root"]).resolve()
    if REPO not in root.parents and root != REPO:
        return
    ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(root)]).returncode == 0
    assert ignored, f"{root} is inside the repository and not ignored"


@then("no landmark cache file or manifest is tracked by git")
def nothing_tracked(ctx: dict) -> None:
    files = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    bad = [f for f in files if f.endswith((".npz", "manifest.jsonl", ".parquet")) and "tests/acceptance" not in f]
    assert not bad, bad


@then("the evidence records the date the Suvi and S-pot request was sent")
def request_sent(ctx: dict) -> None:
    access = load_json(ctx["evidence"] / "access.json")
    parse_when(access.get("suvi_spot_request_sent"), "date the Suvi and S-pot request was sent")
