"""Helpers and steps shared by all features."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from pytest_bdd import parsers, then

from ..finsl_cli import EXIT_CHECK_FAILED, EXIT_MISSING_INPUT, EXIT_OK, Result

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"



@lru_cache(maxsize=None)
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((CONTRACTS / f"{name}.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate(name: str, instance: object) -> None:
    errors = sorted(_validator(name).iter_errors(instance), key=lambda e: list(e.path))
    if errors:
        lines = [f"- {'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:20]]
        raise AssertionError(f"does not match contract {name}:\n" + "\n".join(lines))


def last(ctx: dict) -> Result:
    assert ctx["results"], "no command has been run in this scenario"
    return ctx["results"][-1]


def load_json(path: Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_bool(text: str) -> bool:
    value = text.strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"expected true or false, got {text!r}")
    return value == "true"


@then("the command exits with the success code")
def exits_success(ctx: dict) -> None:
    r = last(ctx)
    assert r.code == EXIT_OK, r.describe()


@then("the command exits with the check-failed code")
def exits_check_failed(ctx: dict) -> None:
    r = last(ctx)
    assert r.code == EXIT_CHECK_FAILED, r.describe()


@then("the command exits with the missing-input code")
def exits_missing_input(ctx: dict) -> None:
    r = last(ctx)
    assert r.code == EXIT_MISSING_INPUT, r.describe()
