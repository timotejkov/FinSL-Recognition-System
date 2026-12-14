"""Recording a live test set: what is stored and which cut answers which prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finsl import testset as S
from finsl.errors import ConfigError


def test_programme_order_is_the_signers_own_and_repeatable() -> None:
    items = list("ABCDEFGH")
    seed = S.programme_seed("S01")
    assert seed == S.programme_seed("S01") != S.programme_seed("S02")
    order = S.shuffled(items, 2, seed)
    assert order == S.shuffled(items, 2, seed)
    assert sorted(order[:8]) == sorted(order[8:]) == items  # each round holds every sign
    assert order[:8] != items and order[:8] != order[8:]
    assert S.shuffled(items, 1, S.programme_seed("S02")) != order[:8]


def test_a_session_is_a_folder_of_its_own_without_pictures(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not a name"):
        S.Recording(tmp_path, "Maija Meikäläinen", {})
    record = S.Recording(tmp_path / "sets", "S01", {"hand": "right"})
    assert not (tmp_path / "sets").exists()  # nothing before the signer has agreed
    folder = record.start()
    assert folder.name == "S01-001"
    header = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert header["schema"] == S.SESSION_SCHEMA and header["signer"] == "S01"
    assert header["hand"] == "right" and "No video" in header["consent"]
    record.prompt(1, "signbank:1", "KOIRA", "KOIRA-1_vid2.mp4", 1000)
    assert not record.cut(900, 990, [("VESI", 0.9)])  # began before the prompt appeared
    assert record.cut(1500, 2100, [("KOIRA", 0.8), ("VESI", 0.1)])
    record.end(3000, 45, 1280, 720)
    assert sorted(p.name for p in folder.iterdir()) == ["events.jsonl", "session.json"]
    assert [e["event"] for e in S.read_events(folder)] == ["prompt", "cut", "cut", "end"]
    assert S.Recording(tmp_path / "sets", "S01", {}).start().name == "S01-002"


def _prompt(n: int, gloss: str, t: int) -> dict:
    return {"event": "prompt", "n": n, "sign": f"s:{n}", "gloss": gloss, "video": "v.mp4", "t": t}


def _cut(first: int, top: list[str] | None) -> dict:
    named = None if top is None else [[g, 0.5] for g in top]
    return {"event": "cut", "first": first, "last": first + 400, "top": named}


def _key(key: str, n: int, t: int) -> dict:
    return {"event": "key", "key": key, "n": n, "t": t}


def test_a_cut_answers_the_prompt_that_was_on_the_screen_when_it_began() -> None:
    events = [
        _cut(500, ["X"]),  # before the first prompt: answers nothing
        _prompt(1, "A", 1000),
        _cut(2000, ["A", "B"]),
        _prompt(2, "B", 3000),
        _cut(2600, ["C"]),  # began under prompt 1, known only after prompt 2 appeared
        _cut(4000, ["C", "D", "E", "F", "B", "G"]),
        _prompt(3, "C", 5000),
        _key(S.NOT_CUT, 3, 9000),
        _prompt(4, "D", 9000),
        _key(S.UNKNOWN, 4, 9500),
        _prompt(5, "E", 9500),
        _cut(10000, None),  # cut, but without hands to name it by
        _prompt(6, "F", 11000),
    ]
    rows = S.attempts(events)
    assert [(r["n"], r["outcome"], r["cuts"], r["top"][:1]) for r in rows] == [
        (1, "answered", 2, ["A"]),
        (2, "answered", 1, ["C"]),
        (3, S.NOT_CUT, 0, []),
        (4, S.UNKNOWN, 0, []),
        (5, "answered", 1, []),
        (6, "open", 0, []),
    ]
    # Prompts 1, 2, 3 and 5 were signed: 4 was not known and 6 never made.
    assert S.summary(rows) == {
        "prompts": 6, "unknown": 1, "signed": 4, "one_cut": 2, "top1": 1, "top5": 2,
    }  # fmt: skip


def test_a_prompt_taken_again_counts_as_shown_the_last_time() -> None:
    events = [
        _prompt(1, "A", 1000),
        _cut(1500, ["Z"]),  # a stray movement
        _prompt(2, "B", 2000),
        _key(S.RETAKE, 1, 2500),
        _prompt(1, "A", 2500),
        _cut(3000, ["A"]),
        _prompt(2, "B", 3500),
        _cut(4000, ["B"]),
    ]
    rows = S.attempts(events)
    assert [(r["n"], r["outcome"], r["cuts"], r["top"]) for r in rows] == [
        (1, "answered", 1, ["A"]),
        (2, "answered", 1, ["B"]),
    ]
    # Taken back and not made again (the session ended): the prompt is left out.
    assert S.attempts([*events[:4]]) == [
        {"n": 2, "sign": "s:2", "gloss": "B", "video": "v.mp4", "outcome": "open", "cuts": 0, "top": []}
    ]  # fmt: skip
