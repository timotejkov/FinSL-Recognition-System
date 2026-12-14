"""Recording a live test set: a signer at a camera makes the signs of a programme one at a
time, and what is kept is enough to measure a recogniser on them later.

A session is a folder ``<signer>-NNN`` with

- ``session.json``: who (a code, never a name) and with what: the hand, the programme and
  its seed, the code version and the model and tagger files by SHA-256;
- ``events.jsonl``: in order, each prompt as it appeared, each cut the recogniser made with
  its best signs, and each key the signer pressed;
- ``stream.npz``: the landmarks of every frame (:func:`finsl.demo.save_stream`).

No picture and no video is stored. The landmarks are personal data all the same.

:func:`attempts` turns the events into one row per prompt. It is the only place that says
which cut answers which prompt, so the live programme and a later measurement agree: a cut
belongs to the prompt that was on the screen when the cut began, and the first cut of a
prompt is the answer. Nothing the recogniser makes of a sign decides what is stored or when
the programme moves on.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .errors import ConfigError
from .io_utils import sha256_file, utc_now, write_json

SESSION_SCHEMA = "finsl.test-session/1"
CONSENT = [
    "This records a test of the sign recogniser.",
    "Only the landmark points of your body, hands and face are stored,",
    "with a code for you instead of your name. No video and no picture.",
    "The recording is used to test the recogniser and for nothing else.",
    "",
    "space: I agree, start        q: quit, nothing is stored",
]
# What a signer can say of a prompt instead of signing it.
NOT_CUT = "not_cut"  # signed, and the recogniser cut nothing: a miss
UNKNOWN = "unknown"  # does not know or use this sign: not a test of the recogniser
RETAKE = "retake"  # the last answer was a stray movement: that prompt again


def programme_seed(signer: str) -> int:
    """The seed of a signer's programme order: the same for the same code, so a session
    can be made again, and different between signers, so no sign is always first."""
    return int.from_bytes(hashlib.sha256(signer.encode("utf-8")).digest()[:4], "big")


def shuffled(items: list[Any], rounds: int, seed: int) -> list[Any]:
    """``items`` ``rounds`` times over, each round in an order of its own."""
    rng = random.Random(seed)
    out: list[Any] = []
    for _ in range(rounds):
        out += rng.sample(items, len(items))
    return out


@dataclass
class Recording:
    """Writes one session. ``start`` makes the folder, so a signer who does not agree
    leaves nothing behind."""

    root: Path
    signer: str
    header: dict[str, Any]  # what the caller knows of the session (hand, files, programme)
    folder: Path | None = field(default=None, init=False)
    shown_ms: int | None = field(default=None, init=False)  # when the prompt appeared

    def __post_init__(self) -> None:
        if not self.signer or not all(c.isalnum() or c in "-_" for c in self.signer):
            raise ConfigError("the signer code is letters, digits, - and _ (not a name)")

    def start(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        n = len(list(self.root.glob(f"{self.signer}-[0-9][0-9][0-9]"))) + 1
        self.folder = self.root / f"{self.signer}-{n:03d}"
        self.folder.mkdir()
        write_json(
            self.folder / "session.json",
            {
                "schema": SESSION_SCHEMA,
                "signer": self.signer,
                "agreed_at": utc_now(),
                "consent": " ".join(line for line in CONSENT[:4]),
                "code_version": __version__,
                **self.header,
            },
        )
        return self.folder

    def _write(self, event: dict[str, Any]) -> None:
        assert self.folder is not None, "start() first"
        with open(self.folder / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def prompt(self, n: int, sign: str, gloss: str, video: str, t_ms: int) -> None:
        """Prompt ``n`` of the programme appeared on the screen."""
        self.shown_ms = t_ms
        self._write(
            {"event": "prompt", "n": n, "sign": sign, "gloss": gloss, "video": video, "t": t_ms}
        )

    def cut(self, first_ms: int, last_ms: int, top: list[tuple[str, float]] | None) -> bool:
        """The recogniser cut a sign; ``top`` are its best signs, None when it could not
        name the cut (no hands). True when the cut answers the prompt on the screen: it
        began after the prompt appeared."""
        self._write({"event": "cut", "first": first_ms, "last": last_ms, "top": top})
        return self.shown_ms is not None and first_ms >= self.shown_ms

    def key(self, what: str, n: int, t_ms: int) -> None:
        """The signer said ``what`` of prompt ``n``."""
        self._write({"event": "key", "key": what, "n": n, "t": t_ms})

    def end(self, t_ms: int, frames: int, width: int, height: int) -> None:
        self._write({"event": "end", "t": t_ms, "frames": frames, "picture": [width, height]})


def read_events(folder: Path) -> list[dict[str, Any]]:
    with open(folder / "events.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def attempts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per prompt of the programme, from the events of a session: the prompt, its
    ``outcome`` (``answered``, :data:`NOT_CUT`, :data:`UNKNOWN`, or ``open`` when the session
    ended first), the ``cuts`` that began while it was on the screen, and the best signs of
    the first of them as ``top``. A prompt that was taken again (:data:`RETAKE`) counts as
    shown the last time only."""
    shown: list[dict[str, Any]] = []  # every appearance of a prompt, in order
    for e in events:
        if e["event"] == "prompt":
            shown.append({**e, "cuts": [], "keys": []})
        elif e["event"] == "cut" and shown:
            # A cut is known only when it has ended, which can be after the next prompt
            # appeared: it belongs to the prompt on the screen when it began.
            at = [p for p in shown if p["t"] <= e["first"]]
            if at:  # a cut from before the first prompt answers nothing
                at[-1]["cuts"].append(e)
        elif e["event"] == "key":
            of = [p for p in shown if p["n"] == e["n"]]
            if of:  # the newest appearance of that prompt
                of[-1]["keys"].append(e["key"])
    rows: dict[int, dict[str, Any]] = {}
    for p in shown:
        if RETAKE in p["keys"]:
            rows.pop(p["n"], None)
            continue
        named = [c for c in p["cuts"] if c["top"]]
        if UNKNOWN in p["keys"]:
            outcome = UNKNOWN
        elif p["cuts"]:
            outcome = "answered"
        else:
            outcome = NOT_CUT if NOT_CUT in p["keys"] else "open"
        rows[p["n"]] = {
            "n": p["n"],
            "sign": p["sign"],
            "gloss": p["gloss"],
            "video": p["video"],
            "outcome": outcome,
            "cuts": len(p["cuts"]),
            "top": [g for g, _ in named[0]["top"]] if named and outcome == "answered" else [],
        }
    return [rows[n] for n in sorted(rows)]


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The counts a session gives: of the prompts the signer signed (all but those they did
    not know and those the session ended before), how many were cut exactly once and how
    many have the sign as the first and among the first five answers."""
    signed = [r for r in rows if r["outcome"] in ("answered", NOT_CUT)]
    return {
        "prompts": len(rows),
        "unknown": sum(r["outcome"] == UNKNOWN for r in rows),
        "signed": len(signed),
        "one_cut": sum(r["cuts"] == 1 for r in signed),
        "top1": sum(r["top"][:1] == [r["gloss"]] for r in signed),
        "top5": sum(r["gloss"] in r["top"][:5] for r in signed),
    }


def file_hashes(paths: list[Path]) -> list[dict[str, str]]:
    return [{"file": p.name, "sha256": sha256_file(p)} for p in paths]
