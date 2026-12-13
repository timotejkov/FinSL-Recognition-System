"""Small, dependency-free helpers for deterministic file output."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import DataFormatError, InputMissingError

_CHUNK = 1 << 20


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialise with sorted keys and no insignificant whitespace (stable hashing)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write via a temporary file in the same directory, then rename."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", dir=p.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def json_text(obj: Any) -> str:
    """Indented JSON with sorted keys: the form of every JSON document the tools write."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2)


def write_json(path: str | os.PathLike[str], obj: Any) -> None:
    atomic_write_bytes(path, (json_text(obj) + "\n").encode("utf-8"))


def read_json(path: str | os.PathLike[str]) -> Any:
    p = Path(path)
    if not p.is_file():
        raise InputMissingError(f"file not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DataFormatError(f"{p}: invalid JSON: {e}") from e


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> None:
    lines = [canonical_json(r) for r in rows]
    text = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_bytes(path, text.encode("utf-8"))


def iter_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise InputMissingError(f"file not found: {p}")
    with p.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise DataFormatError(f"{p}:{n}: invalid JSON: {e}") from e
            if not isinstance(obj, dict):
                raise DataFormatError(f"{p}:{n}: expected a JSON object")
            yield obj


def file_ref(path: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    """Describe an input file for report provenance: path and SHA-256."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "sha256": None}
    return {"path": str(p), "sha256": sha256_file(p)}
