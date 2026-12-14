"""FinSL recognition: data tooling, landmark extraction and recognition engine."""

from typing import Any

__version__ = "0.1.0.dev0"

__all__ = ["Recognizer", "__version__"]


def __getattr__(name: str) -> Any:
    # The recogniser needs torch (the ``train`` or ``demo`` extra); the data tooling does not.
    if name == "Recognizer":
        from .recognizer import Recognizer

        return Recognizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
