"""Common structure of a phase 0 check result (``finsl.check/1``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .. import __version__
from ..errors import EXIT_CHECK_FAILED, EXIT_INPUT_MISSING, EXIT_OK
from ..io_utils import utc_now

CHECK_NAMES = (
    "data-audit",
    "landmark-quality",
    "hardware-benchmark",
    "landmark-compat",
    "transfer",
    "test-signers",
)
STATUS_EXIT = {"pass": EXIT_OK, "fail": EXIT_CHECK_FAILED, "blocked": EXIT_INPUT_MISSING}


@dataclass
class CheckResult:
    check: str
    status: str
    decision: str
    metrics: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    pending_on: str | None = None

    def __post_init__(self) -> None:
        if self.check not in CHECK_NAMES:
            raise ValueError(f"unknown check {self.check!r}")
        if self.status not in STATUS_EXIT:
            raise ValueError(f"unknown status {self.status!r}")
        if self.status == "blocked" and not self.pending_on:
            raise ValueError("a blocked check must say what it is pending on")

    @property
    def exit_code(self) -> int:
        return STATUS_EXIT[self.status]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "finsl.check/1",
            "check": self.check,
            "status": self.status,
            "decision": self.decision,
            "metrics": self.metrics,
            "thresholds": self.thresholds,
            "inputs": self.inputs,
            "pending_on": self.pending_on if self.status == "blocked" else None,
            "code_version": __version__,
            "generated_at": utc_now(),
        }
