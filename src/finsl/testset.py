"""Recording a live test set: a signer at a camera makes the signs of a programme one at a
time. A session stores enough to score any recogniser on it later.

A session is a folder ``<signer>-NNN`` with

- ``session.json``: the signer (a code, never a name), the hand, the programme and its
  seed, the code version, and the SHA-256 of the model and tagger files. A session can
  also list signs ``outside`` the model, prompted once each after the last round;
- ``events.jsonl``: in order, each prompt as it appeared, each cut the recogniser made with
  its best signs (sign id, gloss, probability), and each key the signer pressed;
- ``stream.npz``: the landmarks of every frame (:func:`finsl.stream.save_stream`).

No picture and no video is stored. The landmarks are still personal data.

:func:`attempts` turns the events into one row per prompt. It is the only place that
decides which cut answers which prompt, so the live session and any later scoring agree.
The rule: a cut belongs to the prompt that was on screen when the cut began, and the first
cut of a prompt is its answer. The recogniser's answer never affects what is stored or
when the next prompt appears, and the signer is not shown it.

A prompt names one Signbank variant of a sign (``KATSOA(O_eteen)``), and the model tells
variants apart. Scoring counts the sign (:func:`finsl.data.glosses.sign_name`): an answer
is right when it is the prompted sign, in any variant.

The cuts in ``events.jsonl`` come from the recogniser that ran during the recording.
:func:`rescore` replays the stored landmarks through another recogniser and scores it
against the same prompts and keys.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import __version__
from .data.glosses import sign_name
from .errors import ConfigError, DataFormatError, InputMissingError
from .io_utils import sha256_file, utc_now, write_json
from .model.spot import answer, by_sign, sign_numbers

# In a /1 session the best signs stored with a cut are classes of the model, the variants
# of a sign one by one; from /2 they are signs (:func:`best_signs`).
SESSION_SCHEMA = "finsl.test-session/2"
# What the signer agrees to, as the privacy notice has it, in Finnish and in English. Shown
# before anything is stored and kept word for word in session.json.
CONSENT_FI = [
    "Tämä on viittomien tunnistimen testitallennus.",
    "Tallennetaan vain kehosi, käsiesi ja kasvojesi maamerkkipisteet",
    "sekä koodi nimesi sijasta. Videota tai kuvaa ei tallenneta.",
    "Tallennetta käytetään vain tunnistimen testaamiseen.",
    "Sitä ei käytetä mallien kouluttamiseen, eikä sitä jaeta tai julkaista.",
    "Tallenne säilytetään niin kauan kuin testattuja versioita ylläpidetään.",
    "Voit peruuttaa suostumuksesi milloin tahansa: ilmoita koodisi testin",
    "vetäjälle, niin tallenne poistetaan.",
]
CONSENT = [
    "This records a test of the sign recogniser.",
    "Only the landmark points of your body, hands and face are stored,",
    "with a code for you instead of your name. No video and no picture.",
    "The recording is used to test the recogniser and for nothing else.",
    "It is not used for training and is not shared or published.",
    "It is kept while the tested versions are maintained. You can withdraw",
    "at any time: give your code to the person running the test, and the",
    "recording is deleted.",
]
CONSENT_KEYS_FI = "välilyönti: suostun, aloita        q: lopeta, mitään ei tallenneta"
CONSENT_KEYS = "space: I agree, start        q: quit, nothing is stored"
# What a signer can say of a prompt instead of signing it.
NOT_CUT = "not_cut"  # signed, and the recogniser cut nothing: a miss
UNKNOWN = "unknown"  # does not know or use this sign: not a test of the recogniser
RETAKE = "retake"  # the last answer was a stray movement: that prompt again


def programme_seed(signer: str, session: int) -> int:
    """The seed for the programme order of a signer's ``session``-th recording.

    It depends only on the signer and the session number, so the order can be reproduced.
    It differs between signers and between sessions, so no sign is always first or always
    follows the same sign.
    """
    name = f"{signer}-{session:03d}".encode()
    return int.from_bytes(hashlib.sha256(name).digest()[:4], "big")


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

    # What session.json says the session is and what its signer agreed to. A recording
    # for another purpose (:mod:`finsl.letters`) has its own.
    schema = SESSION_SCHEMA
    consent = {"fi": " ".join(CONSENT_FI), "en": " ".join(CONSENT)}  # noqa: RUF012

    root: Path
    signer: str
    header: dict[str, Any]  # what the caller knows of the session (hand, files, programme)
    folder: Path | None = field(default=None, init=False)
    shown_ms: int | None = field(default=None, init=False)  # when the prompt appeared

    def __post_init__(self) -> None:
        if not self.signer or not all(c.isalnum() or c in "-_" for c in self.signer):
            raise ConfigError("the signer code is letters, digits, - and _ (not a name)")

    def number(self) -> int:
        """The number of the signer's next session: one above the highest there is, so a
        deleted session leaves a gap and no name is used twice."""
        taken = [int(p.name[-3:]) for p in self.root.glob(f"{self.signer}-[0-9][0-9][0-9]")]
        return max(taken, default=0) + 1

    def start(
        self, camera: dict[str, Any] | None = None, framing: dict[str, Any] | None = None
    ) -> Path:
        """Make the session folder; ``camera`` is what was measured of the camera and
        ``framing`` what the framing check before the recording found (None: no check)."""
        self.root.mkdir(parents=True, exist_ok=True)
        self.folder = self.root / f"{self.signer}-{self.number():03d}"
        self.folder.mkdir()
        write_json(
            self.folder / "session.json",
            {
                "schema": self.schema,
                "signer": self.signer,
                "agreed_at": utc_now(),
                "consent": self.consent,
                "code_version": __version__,
                "camera": camera,
                **({} if framing is None else {"framing": framing}),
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

    def cut(self, first_ms: int, last_ms: int, top: list[list[Any]] | None) -> bool:
        """Write down a cut the recogniser made.

        Args:
            first_ms: When the cut began.
            last_ms: When the cut ended.
            top: The best signs as ``[sign id, gloss, probability]``, or None if the cut
                could not be named (no hands).

        Returns:
            True if this cut answers the prompt on screen, which is the case for the first
            cut that began after the prompt appeared.
        """
        self._write(cut_event(first_ms, last_ms, top))
        answers = self.shown_ms is not None and first_ms >= self.shown_ms
        if answers:
            self.shown_ms = None  # answered: what follows waits for the next prompt
        return answers

    def key(self, what: str, n: int, t_ms: int) -> None:
        """The signer said ``what`` of prompt ``n``."""
        self._write({"event": "key", "key": what, "n": n, "t": t_ms})

    def finished(self, t_ms: int) -> None:
        """The last prompt was answered: what is cut from now on is no part of the test."""
        self.shown_ms = None
        self._write({"event": "finished", "t": t_ms})

    def end(self, t_ms: int, frames: int) -> None:
        self._write({"event": "end", "t": t_ms, "frames": frames})


def cut_event(first_ms: int, last_ms: int, top: list[list[Any]] | None) -> dict[str, Any]:
    return {"event": "cut", "first": first_ms, "last": last_ms, "top": top}


def best_signs(
    probs: np.ndarray | None, signs: list[str], glosses: list[str], n: int = 5
) -> list[list[Any]] | None:
    """The ``n`` likeliest signs of a cut.

    Args:
        probs: The probability of every class of the model, or None for a cut that could
            not be named.
        signs: The ids of the model's classes.
        glosses: The ID-glosses of the model's classes.
        n: How many signs to return.

    Returns:
        ``[sign id, gloss, probability]`` per sign, likeliest first: the id and gloss of
        the sign's likeliest variant and the probability of all its variants together.
        None if ``probs`` is None.
    """
    if probs is None:
        return None
    best = by_sign(probs, list(range(len(signs))), sign_numbers(glosses))[:n]
    return [[signs[i], glosses[i], round(p, 4)] for i, p in best]


def read_events(folder: Path) -> list[dict[str, Any]]:
    if not (folder / "events.jsonl").is_file():
        raise InputMissingError(f"no test recording at {folder}")
    with open(folder / "events.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def attempts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn the events of a session into one row per appearance of a prompt.

    A prompt appears again after the signer takes its answer back (:data:`RETAKE`), so
    one prompt can have several rows.

    Args:
        events: The events of a session, from :func:`read_events` or :func:`rescore`.

    Returns:
        One dict per appearance, in order:

        - ``n``, ``sign``, ``gloss``, ``video``: the prompt.
        - ``outcome``: ``"answered"``, :data:`NOT_CUT`, :data:`UNKNOWN`, or ``"open"`` if
          the session ended first.
        - ``retaken``: True if the signer took this answer back.
        - ``cuts``: how many cuts began while the prompt was on screen.
        - ``cut_ms``: when the first of those cuts began; None without a cut.
        - ``top``: the best signs of the first cut as ``[sign, probability]``, the sign
          named without its variant. Empty when that cut had no visible hands; it still
          counts as an answer.

    Note:
        ``finsl.test-session/1`` sessions stored the five best classes of a cut, with
        variants listed separately. Variants of one sign are added up here, but a variant
        outside the stored five is lost, so :func:`summary` is approximate for those
        sessions. :func:`rescore` and :func:`heard` use the probability of every class
        and are exact.
    """
    shown: list[dict[str, Any]] = []  # every appearance of a prompt, in order
    closed: list[list[float]] = []  # [from, until): the programme stood finished
    for e in events:
        if e["event"] == "prompt":
            shown.append({**e, "cuts": [], "keys": []})
            if closed and closed[-1][1] == math.inf:
                closed[-1][1] = e["t"]  # the last answer was taken back: it goes on
        elif e["event"] == "finished":
            closed.append([e["t"], math.inf])
        elif e["event"] == "key":
            of = [p for p in shown if p["n"] == e["n"]]
            if of:  # the newest appearance of that prompt
                of[-1]["keys"].append(e["key"])
    for e in sorted((e for e in events if e["event"] == "cut"), key=lambda e: e["first"]):
        # A cut is known only when it has ended, which can be after the next prompt
        # appeared: it belongs to the prompt on the screen when it began. A cut from before
        # the first prompt or after the last was answered belongs to none.
        at = [p for p in shown if p["t"] <= e["first"]]
        if at and not any(start <= e["first"] < until for start, until in closed):
            at[-1]["cuts"].append(e)
    rows = []
    for p in shown:
        if UNKNOWN in p["keys"]:
            outcome = UNKNOWN
        elif p["cuts"]:
            outcome = "answered"
        else:
            outcome = NOT_CUT if NOT_CUT in p["keys"] else "open"
        first = p["cuts"][0]["top"] if outcome == "answered" else None
        rows.append(
            {
                "n": p["n"],
                "sign": p["sign"],
                "gloss": p["gloss"],
                "video": p["video"],
                "outcome": outcome,
                "retaken": RETAKE in p["keys"],
                "cuts": len(p["cuts"]),
                "cut_ms": p["cuts"][0]["first"] if p["cuts"] else None,
                "top": _signs(first or []),
            }
        )
    return rows


def _signs(top: list[list[Any]]) -> list[list[Any]]:
    """The best signs of a cut as [sign, probability] from its stored [sign id, gloss,
    probability] rows, likeliest first, rows of one sign added up."""
    total: dict[str, float] = {}
    for _, gloss, prob in top:
        total[sign_name(gloss)] = total.get(sign_name(gloss), 0.0) + prob
    return [[sign, round(p, 4)] for sign, p in sorted(total.items(), key=lambda kv: -kv[1])]


def _counts(rows: list[dict[str, Any]], thresholds: tuple[float, ...]) -> dict[str, Any]:
    signed = [r for r in rows if r["outcome"] in ("answered", NOT_CUT)]
    first = [(sign_name(r["gloss"]), r["top"][0] if r["top"] else (None, 0.0)) for r in signed]
    return {
        "signed": len(signed),
        "one_cut": sum(r["cuts"] == 1 for r in signed),
        "top1": sum(sign == best[0] for sign, best in first),
        "top5": sum(sign_name(r["gloss"]) in [s for s, _ in r["top"][:5]] for r in signed),
        # An answer is shown when its probability reaches the threshold.
        "at": {
            f"{th:g}": {
                "shown": sum(best[1] >= th for _, best in first),
                "right": sum(best[1] >= th and sign == best[0] for sign, best in first),
            }
            for th in thresholds
        },
    }


def summary(
    rows: list[dict[str, Any]],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9),
    known: set[str] | None = None,
) -> dict[str, Any]:
    """Count how a session went.

    Args:
        rows: The rows from :func:`attempts`.
        thresholds: The confidence cut-offs to count answers at.
        known: The ids of the model's classes. Prompts for other signs cannot be
            recognised; they are left out of the counts and counted as ``outside_model``.
            None: every prompt is counted.

    Returns:
        ``prompts``, ``unknown`` and ``retakes`` as numbers, and two dicts of counts.
        ``last`` uses the last appearance of each prompt (retaken ones left out);
        ``first`` uses the first, as if nothing could be taken back. Each holds:

        - ``signed``: prompts the signer signed (all but :data:`UNKNOWN` and ``"open"``).
        - ``one_cut``: of those, how many were cut exactly once.
        - ``top1``, ``top5``: how many have the prompted sign as the first answer, and
          among the first five.
        - ``at``: per threshold, how many answers would be ``shown`` and how many of
          those are ``right``.

        With ``known``, also ``outside_model``: the prompts for signs outside the model.
        How many of those got an answer is counted by :func:`heard`.
    """
    last, first = _tries(rows)
    out: dict[str, Any] = {
        "prompts": len(first),
        "unknown": sum(r["outcome"] == UNKNOWN for r in last),
        "retakes": sum(r["retaken"] for r in rows),
    }
    if known is not None:
        out["outside_model"] = sum(r["sign"] not in known for r in first)
        last = [r for r in last if r["sign"] in known]
        first = [r for r in first if r["sign"] in known]
    return {**out, "last": _counts(last, thresholds), "first": _counts(first, thresholds)}


def _tries(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The last and the first appearance of each prompt."""
    last = {r["n"]: r for r in rows if not r["retaken"]}
    # A prompt that was on the screen only until the one before it was taken back was
    # never tried then: its first appearance with an outcome counts as the first.
    first: dict[int, dict[str, Any]] = {}
    for r in [*(r for r in rows if r["outcome"] != "open"), *rows]:
        first.setdefault(r["n"], r)
    return list(last.values()), list(first.values())


def _heard(
    rows: list[dict[str, Any]],
    probs: dict[int, np.ndarray | None],
    signs: list[str],
    allowed: list[int],
    threshold: float,
    strict: bool,
    sign_of: list[int],
    strict_lead: float,
) -> dict[str, int]:
    number = dict(zip(signs, sign_of, strict=True))  # of the sign, by the id of a variant
    listened = {sign_of[i] for i in allowed}
    out = {
        "signed": 0, "one_cut": 0, "answered": 0, "right": 0,
        "outside": 0, "outside_answered": 0, "outside_model": 0, "outside_model_answered": 0,
    }  # fmt: skip
    for r in rows:
        if r["outcome"] not in ("answered", NOT_CUT):
            continue  # not known to the signer, or the session ended first
        row = probs.get(r["cut_ms"]) if r["cut_ms"] is not None else None
        said = (
            None if row is None else answer(row, allowed, threshold, strict, sign_of, strict_lead)
        )
        if number.get(r["sign"]) in listened:
            out["signed"] += 1
            out["one_cut"] += r["cuts"] == 1
            out["answered"] += said is not None
            out["right"] += said is not None and sign_of[said[0]] == number[r["sign"]]
        else:
            out["outside"] += 1
            out["outside_answered"] += said is not None
            if r["sign"] not in number:  # no class of the model at all
                out["outside_model"] += 1
                out["outside_model_answered"] += said is not None
    return out


def heard(
    rows: list[dict[str, Any]],
    probs: dict[int, np.ndarray | None],
    signs: list[str],
    allowed: list[int],
    threshold: float,
    strict: bool = False,
    round_size: int | None = None,
    sign_of: list[int] | None = None,
    strict_lead: float = 1.0,
) -> dict[str, Any]:
    """Count how a session went for a caller that listens for part of the vocabulary.

    Args:
        rows: The :func:`attempts` of a rescored session.
        probs: For each cut, by the ms at which it began, the probability of every class,
            or None for a cut without hands. From :func:`rescore`.
        signs: The ids of the model's classes.
        allowed: Indices into ``signs`` of the classes the caller listens for.
        threshold: The confidence an answer needs (:func:`finsl.model.spot.answer`).
        strict: As in :func:`finsl.model.spot.answer`.
        round_size: The number of signs in the programme. If given, the counts are also
            returned per round.
        sign_of: For each class, the number of its sign
            (:func:`finsl.model.spot.sign_numbers`), so that any variant of the prompted
            sign is the right answer. If None, every class is a sign of its own.
        strict_lead: As in :func:`finsl.model.spot.answer`.

    Returns:
        ``last`` and ``first`` (as in :func:`summary`), each a dict of counts:

        - ``signed``: prompts for an allowed sign that the signer signed.
        - ``one_cut``: of those, how many had exactly one cut.
        - ``answered``: how many got an answer. A prompt with no cut, or whose first cut
          has no hands, is not answered.
        - ``right``: how many answers were the prompted sign.
        - ``outside``: prompts for signs the caller does not listen for.
        - ``outside_answered``: how many of those got an answer. Each is a wrong answer.
        - ``outside_model``, ``outside_model_answered``: the same for the prompts among
          them whose sign is no class of the model (a session's ``outside`` signs).

        With ``round_size``, also ``rounds``: the same counts for each time through the
        programme. Prompt ``n`` belongs to round ``(n - 1) // round_size``.

    Raises:
        ValueError: If ``round_size`` is below 1.
    """
    last, first = _tries(rows)

    numbers = list(range(len(signs))) if sign_of is None else sign_of

    def count(part: list[dict[str, Any]]) -> dict[str, int]:
        return _heard(part, probs, signs, allowed, threshold, strict, numbers, strict_lead)

    out: dict[str, Any] = {"last": count(last), "first": count(first)}
    if round_size is not None:
        if round_size < 1:
            raise ValueError("round_size must be 1 or more")
        n = max((r["n"] for r in rows), default=0)
        out["rounds"] = [
            {
                "last": count([r for r in last if (r["n"] - 1) // round_size == k]),
                "first": count([r for r in first if (r["n"] - 1) // round_size == k]),
            }
            for k in range(-(-n // round_size))
        ]
    return out


def round_size(session: dict[str, Any], rows: list[dict[str, Any]]) -> int | None:
    """The number of prompts in one round of a session.

    Args:
        session: The contents of ``session.json``. Its ``programme`` lists every sign
            once, and the session went through it ``rounds`` times. Signs ``outside`` the
            model follow once after the last round: with :func:`heard` they form one more
            round of their own.
        rows: The rows from :func:`attempts`.

    Returns:
        The number of signs in the programme, or None if the header has no programme.

    Raises:
        DataFormatError: If the programme lists a sign twice, or the session holds more
            prompts than programme times rounds and the outside signs. The rounds could
            then not be told apart.
    """
    programme = session.get("programme")
    if not programme:
        return None
    signs = [row[0] for row in programme]
    outside = [row[0] for row in session.get("outside", [])]
    most = len(signs) * int(session.get("rounds", 1)) + len(outside)
    prompts = max((r["n"] for r in rows), default=0)
    if len(set(signs + outside)) != len(signs) + len(outside) or prompts > most:
        raise DataFormatError("session.json: the programme does not list each sign once a round")
    if outside and len(outside) > len(signs):
        raise DataFormatError("session.json: more signs outside the model than in a round")
    return len(signs)


def pooled(counts: list[dict[str, Any]]) -> dict[str, Any]:
    """Add up the :func:`heard` counts of several sessions.

    Where the sessions have rounds, the counts are also added up round by round: all
    first rounds together, all second rounds, and so on. A session that ended early adds
    nothing to the rounds it did not reach.
    """

    def add(parts: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            which: {k: sum(c[which][k] for c in parts) for k in parts[0][which]}
            for which in ("last", "first")
        }

    out = add(counts)
    rounds = max((len(c.get("rounds", [])) for c in counts), default=0)
    if rounds:
        out["rounds"] = [
            add([c["rounds"][k] for c in counts if k < len(c.get("rounds", []))])
            for k in range(rounds)
        ]
    return out


class Cuts(Protocol):
    """What :func:`rescore` needs of a recogniser (:class:`finsl.stream.TagRecogniser`)."""

    def feed(self, t_ms: int, points: np.ndarray) -> Any: ...

    def end(self) -> Any: ...

    def take_cuts(self) -> list[tuple[int, int, np.ndarray | None]]: ...


def rescore(
    folder: Path,
    recogniser: Cuts,
    signs: list[str],
    glosses: list[str],
    probs_out: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray | None]]:
    """Re-segment a recorded session with another recogniser.

    The stored landmarks are replayed through ``recogniser``. Prompts and keys are kept
    as recorded. Pass the returned events to :func:`attempts` and :func:`summary` to
    score that recogniser.

    Args:
        folder: The session folder.
        recogniser: A recogniser set to cut signs one at a time, as during the recording.
        signs: The ids of the model's classes.
        glosses: The ID-glosses of the model's classes.
        probs_out: If given, an ``.npz`` file to write with ``first_ms``, ``last_ms`` and
            ``probs`` per cut (a row of NaN for a cut without hands) and ``signs``. An
            answer within any part of the vocabulary can be worked out from it.

    Returns:
        A pair ``(events, probs)``:

        - ``events``: the session's events, with its cuts replaced by the new ones. Each
          cut holds its five best signs (:func:`best_signs`).
        - ``probs``: for each cut, by the ms at which it began, the probability of every
          class in ``signs``, or None for a cut without hands. ``1 - sum(row)`` is the
          probability of the model's "other sign" class. :func:`heard` reads this.
    """
    events = [e for e in read_events(folder) if e["event"] != "cut"]
    if not (folder / "stream.npz").is_file():
        raise InputMissingError(f"{folder}: no stream.npz")
    with np.load(folder / "stream.npz") as doc:
        if not {"t_ms", "points"} <= set(doc.files):
            raise DataFormatError(f"{folder / 'stream.npz'}: not a saved stream")
        t_ms, points = doc["t_ms"], doc["points"]
    found = []  # taken frame by frame: a recogniser holds only its newest cuts
    for t, p in zip(t_ms, points, strict=True):
        recogniser.feed(int(t), p)
        found += recogniser.take_cuts()
    while recogniser.end() is not None:
        pass
    found += recogniser.take_cuts()
    if probs_out is not None:
        rows = [np.full(len(signs), np.nan) if p is None else p for _, _, p in found]
        np.savez(
            probs_out,
            first_ms=np.array([a for a, _, _ in found], np.int64),
            last_ms=np.array([b for _, b, _ in found], np.int64),
            probs=np.array(rows, np.float32).reshape(len(found), len(signs)),
            signs=np.array(signs),
        )
    events += [cut_event(a, b, best_signs(p, signs, glosses)) for a, b, p in found]
    return events, {a: p for a, _, p in found}


def file_hashes(paths: list[Path]) -> list[dict[str, str]]:
    return [{"file": p.name, "sha256": sha256_file(p)} for p in paths]


def read_programme(path: Path) -> list[tuple[str, str, str]]:
    """The signs of a test from a tab-separated file with the columns ``sign_id``,
    ``gloss`` and ``video`` (the file name of the reference video to show)."""
    if not path.is_file():
        raise InputMissingError(f"programme not found: {path}")
    lines = [ln.rstrip("\n").split("\t") for ln in path.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if any(cell.strip() for cell in ln)]
    if not lines or [c.strip() for c in lines[0]] != ["sign_id", "gloss", "video"]:
        raise DataFormatError(f"{path}: the first line must be sign_id, gloss, video (tabs)")
    rows = [tuple(c.strip() for c in ln) for ln in lines[1:]]
    if not rows or any(len(r) != 3 or not all(r) for r in rows):
        raise DataFormatError(f"{path}: every line needs a sign id, a gloss and a video")
    if len({r[0] for r in rows}) != len(rows):
        raise DataFormatError(f"{path}: a sign id is listed twice")
    return rows  # type: ignore[return-value]
