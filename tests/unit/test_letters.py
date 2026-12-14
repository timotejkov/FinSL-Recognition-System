"""Letter samples: the programme, the events and what counts as a sample."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl import letters as L
from finsl.errors import ConfigError
from finsl.testset import programme_seed, shuffled


def _prompt(n: int, letter: str, t: int) -> dict[str, Any]:
    return {"event": "prompt", "n": n, "letter": letter, "t": t}


def _key(what: str, n: int, t: int) -> dict[str, Any]:
    return {"event": "key", "key": what, "n": n, "t": t}


def test_the_alphabet_has_the_finnish_letters_once_each() -> None:
    assert len(L.LETTERS) == len(set(L.LETTERS)) == 29
    assert L.LETTERS[-3:] == ["Å", "Ä", "Ö"]


def test_a_sample_runs_from_the_appearance_of_a_letter_to_done() -> None:
    events = [
        _prompt(1, "K", 100),
        _key(L.DONE, 1, 2100),
        _prompt(2, "Ä", 2140),
        _key(L.CANNOT, 2, 5000),  # no sample
        _prompt(3, "A", 5040),
        _key(L.DONE, 3, 7000),
        {"event": "finished", "t": 7000},
        {"event": "end", "t": 9000, "frames": 200},
    ]
    assert L.samples(events) == [
        {"n": 1, "letter": "K", "start_ms": 100, "end_ms": 2100, "hand_down": True},
        {"n": 3, "letter": "A", "start_ms": 5040, "end_ms": 7000, "hand_down": True},
    ]


def test_a_letter_made_again_counts_as_it_was_made_last() -> None:
    events = [
        _prompt(1, "K", 100),
        _key(L.DONE, 1, 2000),
        _prompt(2, "A", 2040),
        _key(L.AGAIN, 1, 3000),  # K was wrong: A is left, K appears again
        _prompt(1, "K", 3040),
        _key(L.DONE, 1, 5000),
        _prompt(2, "A", 5040),
        _key(L.DONE, 2, 7000),
        _prompt(3, "B", 7040),
        _key(L.DONE, 3, 8000),
        _key(L.AGAIN, 3, 9000),  # taken back and the session ended: no sample of B
        _prompt(3, "B", 9040),
    ]
    assert [(s["letter"], s["start_ms"], s["end_ms"]) for s in L.samples(events)] == [
        ("K", 3040, 5000),
        ("A", 5040, 7000),
    ]


def test_the_programme_moves_on_keys_and_back_on_again() -> None:
    programme = L.Programme(["K", "A"])
    assert programme.press(L.AGAIN) is None  # nothing before the first letter
    assert (programme.current, programme.press(L.DONE)) == ("K", 1)
    assert (programme.current, programme.press(L.CANNOT)) == ("A", 2)
    assert programme.current is None
    assert programme.press(L.DONE) is None  # through: only a letter taken back goes on
    assert (programme.press(L.AGAIN), programme.current) == (2, "A")
    assert (programme.press(L.AGAIN), programme.current) == (1, "K")


def test_a_session_says_what_it_is_for_and_what_was_agreed(tmp_path: Path) -> None:
    session = L.Session(tmp_path, "L01", {"rounds": 3}, hand="left")
    seed = programme_seed("L01", session.number())
    order = shuffled(L.LETTERS, 3, seed)
    assert len(order) == 87 and sorted(order[:29]) == sorted(L.LETTERS)
    assert order[:29] != order[29:58]
    folder = session.start({"picture": [1280, 720], "fps": 30.0})
    session.letter(1, order[0], 40, hand_down=False)
    session.key(L.DONE, 1, 1500)
    session.end(2000, 50)
    header = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert folder.name == "L01-001"
    assert (header["schema"], header["purpose"]) == ("finsl.letter-session/1", "letter-samples")
    assert (header["hand"], header["rounds"]) == ("left", 3)
    with pytest.raises(ConfigError, match="right or left"):
        L.Session(tmp_path, "L02", {}, hand="auto")
    assert "koulutetaan" in header["consent"]["fi"] and "train" in header["consent"]["en"]
    assert "test" not in header["consent"]["en"]
    assert "testaamiseen" not in header["consent"]["fi"]  # not the test recording's text
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text("utf-8").splitlines()]
    assert L.samples(events) == [
        {"n": 1, "letter": order[0], "start_ms": 40, "end_ms": 1500, "hand_down": False}
    ]


def test_the_page_shows_the_letter_large_and_closes_when_through() -> None:
    lines = L.page_lines("Ä", 5, 87, "move back: your shoulders fill the picture", 900)
    assert ("Ä", 300) in lines and lines[0][0].endswith("5 / 87")
    assert any("move back" in text for text, _ in lines)
    waiting = L.page_lines("", 5, 87, None, 900)
    assert any("lower your hand" in text for text, _ in waiting)
    assert not any(text == "Ä" for text, _ in waiting)
    done = L.page_lines(None, 88, 87, None, 900)
    assert len(done) == 2 and "sulkeutuu" in done[1][0]


def test_the_consent_page_of_letter_samples_has_its_own_text() -> None:
    from finsl.demo import consent_page

    page = consent_page("L01", (L.CONSENT_FI, L.CONSENT))
    assert page.shape == (760, 1280, 3)
    assert (page != consent_page("L01")).any()


def test_a_hand_is_down_well_below_the_shoulders_or_out_of_the_picture() -> None:
    from finsl.model import features

    pose = features.SLICES["pose"].start
    points = np.full((features.N_POINTS, 2), np.nan, np.float32)
    assert not L.hand_down(points, "right")  # nobody in the picture: nothing can be said
    points[pose + 11], points[pose + 12] = (1.0, 0.3), (0.7, 0.3)  # shoulders 0.3 wide
    assert L.hand_down(points, "right")  # the wrist is not in the picture
    points[pose + 16] = (0.7, 0.45)  # half a shoulder width below: where letters are made
    assert not L.hand_down(points, "right")
    assert L.hand_down(points, "left")  # the other hand is still out of the picture
    points[pose + 16] = (0.7, 0.75)  # one and a half below: at rest
    assert L.hand_down(points, "right")
    points[pose + 16] = (0.7, 1.2)  # guessed below the edge of the picture
    assert L.hand_down(points, "right")
