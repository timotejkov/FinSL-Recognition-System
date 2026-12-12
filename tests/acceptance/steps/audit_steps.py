"""Steps for the data audit."""

from __future__ import annotations

import json

from pytest_bdd import given, parsers, then, when

from ..builders import make_video, synthetic_manifest_rows, write_jsonl
from .common import load_json, validate
from .import_steps import manifest_rows, table_dicts


FIXTURE_VIDEO = dict(seconds=4.0, fps=25, width=320, height=240)


def shared_video(ctx: dict):
    path = ctx["tmp"] / "corpus" / "video" / "shared.mp4"
    if not path.exists():
        make_video(path, **FIXTURE_VIDEO)
    return path


def append_rows(ctx: dict, rows: list[dict]) -> None:
    existing = manifest_rows(ctx) if ctx["manifest"].exists() else []
    write_jsonl(ctx["manifest"], existing + rows)


def run_audit(ctx: dict, finsl, min_tokens: int | None = None, min_signers: int | None = None, out_name: str = "audit.json") -> None:
    ctx["cache"].mkdir(parents=True, exist_ok=True)
    out = ctx["reports"] / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    result = finsl.audit(ctx["manifest"], ctx["cache"], out, min_tokens, min_signers)
    ctx["results"].append(result)
    assert result.code == 0, result.describe()
    ctx.setdefault("audits", []).append(out)
    ctx["audit_path"] = out


def audit(ctx: dict) -> dict:
    return load_json(ctx["audit_path"])


@given("a manifest with lexical signs:")
def manifest_with_signs(ctx: dict, datatable: list[list[str]]) -> None:
    spec = [(r["gloss"], int(r["tokens"]), int(r["signers"])) for r in table_dicts(datatable)]
    append_rows(ctx, synthetic_manifest_rows(spec, shared_video(ctx)))


@given(parsers.parse("a manifest with {n:d} lexical signs of {tokens:d} tokens from {signers:d} signers each"))
def manifest_with_n_signs(ctx: dict, n: int, tokens: int, signers: int) -> None:
    spec = [(f"SIGN-{i:03d}", tokens, signers) for i in range(n)]
    append_rows(ctx, synthetic_manifest_rows(spec, shared_video(ctx)))


@given(parsers.parse('the manifest also has {n:d} "{category}" tokens glossed "{gloss}" from {signers:d} signers'))
def manifest_extra_tokens(ctx: dict, n: int, category: str, gloss: str, signers: int) -> None:
    rows = synthetic_manifest_rows([(gloss, n, signers)], shared_video(ctx))
    for r in rows:
        r["category"] = category
        r["clip_id"] = r["clip_id"].replace("syn-", f"syn-{category}-")
    append_rows(ctx, rows)


@given(parsers.parse('the manifest also has {n:d} Signbank citation clips glossed "{gloss}"'))
def manifest_extra_citations(ctx: dict, n: int, gloss: str) -> None:
    rows = synthetic_manifest_rows([(gloss, n, n)], shared_video(ctx))
    for i, r in enumerate(rows):
        r.update(source="signbank", signer_id=f"SB-{i}", fold=None, sign_id=f"signbank:{9000 + i}",
                 clip_id=f"signbank-{gloss}-{i}")
    append_rows(ctx, rows)


@when("I run the audit")
def run_audit_step(ctx: dict, finsl) -> None:
    run_audit(ctx, finsl)


@when("I run the audit again")
def run_audit_again(ctx: dict, finsl) -> None:
    run_audit(ctx, finsl, out_name="audit-2.json")


@when(parsers.parse("I run the audit with at least {tokens:d} tokens from at least {signers:d} signers"))
def run_audit_thresholds(ctx: dict, finsl, tokens: int, signers: int) -> None:
    run_audit(ctx, finsl, tokens, signers)


@given("I have run the audit")
def have_run_audit(ctx: dict, finsl) -> None:
    run_audit(ctx, finsl)


@then("the audit matches the audit contract")
def audit_contract(ctx: dict) -> None:
    validate("audit", audit(ctx))


@then(parsers.parse('the candidate signs are "{glosses}" in this order'))
def candidates_in_order(ctx: dict, glosses: str) -> None:
    expected = [g.strip() for g in glosses.split(",")]
    got = [c["gloss"] for c in audit(ctx)["candidates"]]
    assert got == expected, f"candidates {got}, expected {expected}"


@then("there are no candidate signs")
def no_candidates(ctx: dict) -> None:
    assert audit(ctx)["candidates"] == []


@then(parsers.parse("the audit records thresholds of {tokens:d} tokens and {signers:d} signers"))
def audit_thresholds(ctx: dict, tokens: int, signers: int) -> None:
    t = audit(ctx)["thresholds"]
    assert (t["min_tokens"], t["min_signers"]) == (tokens, signers), t


@then(parsers.parse("the audit counts {n:d} fingerspelled tokens"))
def audit_fingerspelled(ctx: dict, n: int) -> None:
    assert audit(ctx)["fingerspelled_tokens"] == n


@then(parsers.parse("the audit reports a frame rate of {fps:d} fps and a resolution of {res}"))
def audit_video(ctx: dict, fps: int, res: str) -> None:
    video = audit(ctx)["video"]
    text = json.dumps(video)
    fps_values = video["fps"] if isinstance(video["fps"], dict) else {str(video["fps"]): 1}
    assert any(abs(float(k) - fps) < 0.5 for k in fps_values), f"frame rate {fps} not in {video['fps']}"
    assert res in text.replace(" ", "").replace("×", "x"), f"resolution {res} not in {video['resolutions']}"


@then("both audit reports are identical apart from their generation time")
def audits_identical(ctx: dict) -> None:
    a, b = (load_json(p) for p in ctx["audits"][-2:])
    for d in (a, b):
        d.pop("generated_at", None)
    assert a == b
