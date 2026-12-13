"""Load the packaged JSON Schemas and validate documents against them."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator

from .errors import SchemaValidationError

SCHEMA_FILES = {
    "finsl.manifest/1": "manifest.schema.json",
    "finsl.audit/1": "audit.schema.json",
    "finsl.check/1": "check.schema.json",
    "finsl.gate/1": "gate.schema.json",
    "finsl.extract/1": "extract.schema.json",
    "finsl.dictionary-entry/1": "dictionary_entry.schema.json",
    "finsl.waiver/1": "waiver.schema.json",
}


@cache
def load_schema(name: str) -> dict[str, Any]:
    """Return the schema registered under ``name`` (e.g. ``"finsl.manifest/1"``)."""
    try:
        filename = SCHEMA_FILES[name]
    except KeyError as e:
        raise KeyError(f"unknown schema {name!r}; known: {sorted(SCHEMA_FILES)}") from e
    text = resources.files("finsl.schemas").joinpath(filename).read_text(encoding="utf-8")
    schema: dict[str, Any] = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return schema


@cache
def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(load_schema(name))


def validation_errors(name: str, doc: Any) -> list[str]:
    """Return human-readable validation errors (empty when valid)."""
    errs = sorted(_validator(name).iter_errors(doc), key=lambda e: list(e.absolute_path))
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errs]


def validate(name: str, doc: Any, where: str = "") -> None:
    """Raise :class:`SchemaValidationError` if ``doc`` does not conform to ``name``."""
    errors = validation_errors(name, doc)
    if errors:
        prefix = f"{where}: " if where else ""
        shown = "; ".join(errors[:5])
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        raise SchemaValidationError(f"{prefix}does not conform to {name}: {shown}{more}")
