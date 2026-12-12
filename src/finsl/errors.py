"""Typed errors and the command-line exit codes they map to (NFR-REL-01)."""

from __future__ import annotations

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_USAGE = 2
EXIT_INPUT_MISSING = 3


class FinslError(Exception):
    """Base class for all errors raised by the library."""

    exit_code = EXIT_USAGE


class ConfigError(FinslError):
    """Invalid configuration or command-line arguments."""

    exit_code = EXIT_USAGE


class InputMissingError(FinslError):
    """A required input file or directory does not exist."""

    exit_code = EXIT_INPUT_MISSING


class DataFormatError(FinslError):
    """An input file exists but cannot be parsed or fails validation."""

    exit_code = EXIT_USAGE


class SchemaValidationError(DataFormatError):
    """A document does not conform to its JSON Schema."""


class BackendError(FinslError):
    """The landmark backend failed or is not installed."""

    exit_code = EXIT_INPUT_MISSING
