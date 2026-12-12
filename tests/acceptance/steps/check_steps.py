"""Steps for the phase 0 checks."""

from __future__ import annotations

import json

from pytest_bdd import given, parsers, then, when

from ..builders import make_video, write_gislr_reference
from ..finsl_cli import EXIT_MISSING_INPUT, report_path
from .common import load_json, parse_bool, validate
from .import_steps import table_dicts



def report(ctx: dict) -> dict:
    return load_json(ctx["check_report"])


def run(ctx: dict, finsl, name: str, **inputs) -> None:
    ctx["reports"].mkdir(parents=True, exist_ok=True)
    out = report_path(ctx["reports"], name)
    result = finsl.check(name, out, **inputs)
    ctx["results"].append(result)
    assert result.code in (0, 1, EXIT_MISSING_INPUT), result.describe()
    assert out.exists(), f"check wrote no report\n{result.describe()}"
    ctx["check_report"] = out


def metric(r: dict, *names: str):
    """Find the first of several metric names, in metrics or at top level."""
    for source in (r.get("metrics", {}), r):
        for n in names:
            if n in source:
                return source[n]
    raise AssertionError(f"none of {names} in report metrics: {sorted(r.get('metrics', {}))}")


# --------------------------------------------------------------------------- inputs


@given(parsers.parse("the audit reports hands detected in {share:f} of token frames"))
def audit_hands_share(ctx: dict, share: float) -> None:
    data = load_json(ctx["audit_path"])
    data["hands_detected_share"]["overall"] = share
    data["hands_detected_share"]["per_signer"] = {s: share for s in data["hands_detected_share"].get("per_signer", {})}
    # The share stands for a measurement over every eligible token: full landmark coverage.
    hands = data["hands_detected_share"]
    hands["coverage"] = 1.0
    if "tokens_eligible" in hands:
        hands["tokens_measured"] = hands["tokens_eligible"]
    ctx["audit_path"].write_text(json.dumps(data), encoding="utf-8")


@given("the audit has no landmark measurements")
def audit_no_landmarks(ctx: dict) -> None:
    data = load_json(ctx["audit_path"])
    share = data["hands_detected_share"]
    share.update(overall=None, per_signer={})
    for key, empty in (("any_hand", None), ("tokens_measured", 0), ("frames_measured", 0)):
        if key in share:
            share[key] = empty
    ctx["audit_path"].write_text(json.dumps(data), encoding="utf-8")


@given("a pretraining landmark file in the Kaggle isolated-sign layout")
def gislr_reference(ctx: dict) -> None:
    ctx["reference"] = write_gislr_reference(ctx["tmp"] / "pretraining" / "sample.parquet")


@given("a test-signer roster:")
def roster(ctx: dict, datatable: list[list[str]]) -> None:
    signers = [
        {"id": r["id"], "fluent": parse_bool(r["fluent"]), "consent": parse_bool(r["consent"]),
         "in_training": parse_bool(r["in_training"])}
        for r in table_dicts(datatable)
    ]
    path = ctx["tmp"] / "evidence" / "test_signers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"signers": signers}), encoding="utf-8")
    ctx["roster"] = path


@given(parsers.parse("a synthetic 720p webcam recording of {seconds:d} seconds at {fps:d} fps"))
def webcam_recording(ctx: dict, seconds: int, fps: int) -> None:
    ctx["recording"] = make_video(ctx["tmp"] / "bench" / "webcam.mp4", seconds=seconds, fps=fps, width=1280, height=720)


# --------------------------------------------------------------------------- runs


@when(parsers.parse('I run the "{name}" check'))
def run_check_audit(ctx: dict, finsl, name: str) -> None:
    run(ctx, finsl, name, audit=ctx["audit_path"])


@when(parsers.parse('I run the "{name}" check with that reference'))
def run_check_reference(ctx: dict, finsl, name: str) -> None:
    run(ctx, finsl, name, reference=ctx["reference"])


@when(parsers.parse('I run the "{name}" check without inputs'))
def run_check_no_inputs(ctx: dict, finsl, name: str) -> None:
    run(ctx, finsl, name)


@when(parsers.parse('I run the "{name}" check with that roster'))
def run_check_roster(ctx: dict, finsl, name: str) -> None:
    run(ctx, finsl, name, roster=ctx["roster"])


@when(parsers.parse('I run the "{name}" check on that recording'))
def run_check_video(ctx: dict, finsl, name: str) -> None:
    run(ctx, finsl, name, video=ctx["recording"], frames=300)


# --------------------------------------------------------------------------- outcomes


@then("the check matches the check contract")
def check_contract(ctx: dict) -> None:
    validate("check", report(ctx))


@then(parsers.re(r'the check status is "(?P<status>pass|fail|blocked)"'))
def check_status(ctx: dict, status: str) -> None:
    r = report(ctx)
    assert r["status"] == status, f"status {r['status']!r}, expected {status!r}; decision: {r.get('decision')}"
    expected_code = {"pass": 0, "fail": 1, "blocked": EXIT_MISSING_INPUT}[status]
    assert ctx["results"][-1].code == expected_code, ctx["results"][-1].describe()


@then('the check status is "not pass"')
def check_status_not(ctx: dict) -> None:
    r = report(ctx)
    assert r["status"] != "pass", r
    assert ctx["results"][-1].code != 0


@then(parsers.parse("the check reports {n:d} candidate signs"))
def check_candidates(ctx: dict, n: int) -> None:
    value = metric(report(ctx), "candidate_signs", "candidates")
    assert (len(value) if isinstance(value, list) else value) == n, value


@then(parsers.parse('the check decision mentions "{text}"'))
def check_decision_mentions(ctx: dict, text: str) -> None:
    decision = report(ctx).get("decision") or ""
    assert text.lower() in decision.lower(), f"decision {decision!r} does not mention {text!r}"


@then("the check names what it is pending on")
def check_pending_on(ctx: dict) -> None:
    assert (report(ctx).get("pending_on") or "").strip()


@then("the check reports 21 shared points for each hand")
def check_shared_hands(ctx: dict) -> None:
    shared = metric(report(ctx), "shared_points", "shared")
    assert shared["left_hand"] == 21 and shared["right_hand"] == 21, shared


@then("the check reports 33 shared body points")
def check_shared_body(ctx: dict) -> None:
    assert metric(report(ctx), "shared_points", "shared")["pose"] == 33


@then("the check reports 468 shared face points")
def check_shared_face(ctx: dict) -> None:
    assert metric(report(ctx), "shared_points", "shared")["face"] == 468


@then('the check report contains no field named "name", "email" or "phone"')
def check_no_pii(ctx: dict) -> None:
    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)

    found = {k for k in keys(report(ctx)) if k.lower() in {"name", "email", "phone"}}
    assert not found, found


SPEC_FIELDS = ("cpu_model", "physical_cores", "instruction_set", "ram_gb", "os", "python", "backend_version")


@then("the check records the CPU model, physical cores, instruction set, memory, operating system, Python and backend versions")
def check_machine_spec(ctx: dict) -> None:
    r = report(ctx)
    machine = r.get("machine") or r.get("metrics", {}).get("machine") or r.get("inputs", {}).get("machine")
    assert isinstance(machine, dict), "no machine record in the report"
    missing = [f for f in SPEC_FIELDS if machine.get(f) in (None, "")]
    assert not missing, f"machine record lacks {missing}: {machine}"


@then("the check records whether the machine is within the reference class")
def check_reference_class(ctx: dict) -> None:
    assert isinstance(metric(report(ctx), "within_reference_class"), bool)


@then("the check records the sustained frame rate and the 95th percentile frame latency")
def check_perf(ctx: dict) -> None:
    r = report(ctx)
    assert float(metric(r, "fps", "sustained_fps")) > 0
    assert float(metric(r, "latency_p95_ms", "p95_ms", "frame_latency_p95_ms")) > 0


@then('the check status is not "pass" unless the machine is within the reference class')
def check_not_pass_outside_class(ctx: dict) -> None:
    r = report(ctx)
    if not metric(r, "within_reference_class"):
        assert r["status"] != "pass", "benchmark passed on a machine outside the reference class"
