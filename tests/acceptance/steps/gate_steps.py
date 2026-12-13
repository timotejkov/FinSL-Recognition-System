"""Steps that verify the M0 evidence on the real data root."""

from __future__ import annotations

import subprocess
from datetime import date, datetime
from pathlib import Path

from pytest_bdd import given, parsers, then

from ..finsl_cli import CHECK_NAMES, report_path
from ..builders import sha256_file
from .audit_steps import run_audit
from .common import load_json
from .import_steps import manifest_rows


REPO = Path(__file__).resolve().parents[3]


def parse_when(value: object, what: str = "date") -> datetime:
    assert value, f"the evidence records no {what}"
    text = str(value).replace("Z", "+00:00")
    try:
        d = datetime.fromisoformat(text)
    except ValueError:
        d = datetime.combine(date.fromisoformat(text[:10]), datetime.min.time())
    return d.replace(tzinfo=None)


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
