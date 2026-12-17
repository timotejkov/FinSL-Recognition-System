"""Recording a live test set: what is stored and which cut answers which prompt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl import testset as S
from finsl.errors import ConfigError, DataFormatError
from finsl.model.spot import sign_numbers


def test_programme_order_is_the_signers_own_and_repeatable() -> None:
    items = list("ABCDEFGH")
    seed = S.programme_seed("S01", 1)
    assert seed == S.programme_seed("S01", 1) != S.programme_seed("S02", 1)
    assert seed != S.programme_seed("S01", 2)  # a signer's next session is in another order
    order = S.shuffled(items, 2, seed)
    assert order == S.shuffled(items, 2, seed)
    assert sorted(order[:8]) == sorted(order[8:]) == items  # each round holds every sign
    assert order[:8] != items and order[:8] != order[8:]
    assert S.shuffled(items, 1, S.programme_seed("S02", 1)) != order[:8]


def test_a_programme_file_lists_sign_gloss_and_video(tmp_path: Path) -> None:
    path = tmp_path / "signs.tsv"
    path.write_text("sign_id\tgloss\tvideo\ns:1\tKOIRA\tKOIRA-1_vid2.mp4\n\ns:2\tVESI\tv.mp4\n")
    assert S.read_programme(path) == [
        ("s:1", "KOIRA", "KOIRA-1_vid2.mp4"),
        ("s:2", "VESI", "v.mp4"),
    ]
    for text in (
        "gloss\tvideo\nA\tv.mp4\n",
        "sign_id\tgloss\tvideo\ns:1\tA\n",
        "sign_id\tgloss\tvideo\n",
    ):
        path.write_text(text)
        with pytest.raises(DataFormatError):
            S.read_programme(path)
    path.write_text("sign_id\tgloss\tvideo\ns:1\tA\tv.mp4\ns:1\tB\tw.mp4\n")
    with pytest.raises(DataFormatError, match="twice"):
        S.read_programme(path)


def test_a_session_is_a_folder_of_its_own_without_pictures(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not a name"):
        S.Recording(tmp_path, "Maija Meikäläinen", {})
    record = S.Recording(tmp_path / "sets", "S01", {"hand": "right"})
    assert not (tmp_path / "sets").exists()  # nothing before the signer has agreed
    folder = record.start({"picture": [1280, 720], "fps": 14.8})
    assert folder.name == "S01-001"
    header = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert header["schema"] == S.SESSION_SCHEMA and header["signer"] == "S01"
    assert header["hand"] == "right" and "No video" in header["consent"]["en"]
    # The words the signer agreed to are kept with the session, in both languages shown.
    assert "not used for training" in header["consent"]["en"]
    assert "withdraw" in header["consent"]["en"] and "peruuttaa" in header["consent"]["fi"]
    assert len(S.CONSENT_FI) == len(S.CONSENT)
    assert header["camera"] == {"picture": [1280, 720], "fps": 14.8}
    record.prompt(1, "s:1", "KOIRA", "KOIRA-1_vid2.mp4", 1000)
    assert not record.cut(900, 990, [["s:2", "VESI", 0.9]])  # began before the prompt
    assert record.cut(1500, 2100, [["s:1", "KOIRA", 0.8], ["s:2", "VESI", 0.1]])
    assert not record.cut(2800, 3000, None)  # one answer to a prompt
    record.finished(3100)
    record.end(3200, 48)
    assert sorted(p.name for p in folder.iterdir()) == ["events.jsonl", "session.json"]
    kinds = [e["event"] for e in S.read_events(folder)]
    assert kinds == ["prompt", "cut", "cut", "cut", "finished", "end"]
    assert "framing" not in header  # a recording from a video has no framing check
    framing = {"passed": True, "shoulder_width": 0.34, "shoulders_y": 0.4, "wrists_y": [0.8, 0.8]}
    second = S.Recording(tmp_path / "sets", "S01", {}).start(framing=framing)
    assert second.name == "S01-002"
    assert json.loads((second / "session.json").read_text(encoding="utf-8"))["framing"] == framing
    # A session that was deleted leaves a gap: no name is given twice.
    folder.rename(tmp_path / "gone")
    assert S.Recording(tmp_path / "sets", "S01", {}).start().name == "S01-003"


def _prompt(n: int, t: int) -> dict[str, Any]:
    return {"event": "prompt", "n": n, "sign": f"s:{n}", "gloss": f"G{n}", "video": "v.mp4", "t": t}


def _cut(first: int, *top: tuple[int, float]) -> dict[str, Any]:
    """A cut named as the signs of these prompts with these probabilities; none: no hands."""
    named = [[f"s:{n}", f"G{n}", p] for n, p in top] or None
    return {"event": "cut", "first": first, "last": first + 400, "top": named}


def _key(key: str, n: int, t: int) -> dict[str, Any]:
    return {"event": "key", "key": key, "n": n, "t": t}


def test_a_cut_answers_the_prompt_that_was_on_the_screen_when_it_began() -> None:
    events = [
        _cut(500, (9, 0.9)),  # before the first prompt: answers nothing
        _prompt(1, 1000),
        _cut(2000, (1, 0.8), (2, 0.1)),
        _prompt(2, 3000),
        _cut(2600, (3, 0.9)),  # began under prompt 1, known only after prompt 2 appeared
        _cut(4000, (3, 0.4), (4, 0.2), (5, 0.1), (6, 0.1), (2, 0.05), (7, 0.01)),
        _prompt(3, 5000),
        _key(S.NOT_CUT, 3, 9000),
        _prompt(4, 9000),
        _key(S.UNKNOWN, 4, 9500),
        _prompt(5, 9500),
        _cut(10000),  # cut, but without hands to name it by: an answer, and a wrong one
        _cut(10600, (5, 0.9)),
        _prompt(6, 11000),
        _cut(11500, (6, 0.6)),
        {"event": "finished", "t": 12500},
        _cut(13000, (1, 0.9)),  # after the last answer: no part of the test
        _prompt(7, 99000),
    ]
    rows = S.attempts(events)
    assert [(r["n"], r["outcome"], r["cuts"], r["top"][:1]) for r in rows] == [
        (1, "answered", 2, [["G1", 0.8]]),
        (2, "answered", 1, [["G3", 0.4]]),
        (3, S.NOT_CUT, 0, []),
        (4, S.UNKNOWN, 0, []),
        (5, "answered", 2, []),
        (6, "answered", 1, [["G6", 0.6]]),
        (7, "open", 0, []),
    ]
    assert not any(r["retaken"] for r in rows)
    got = S.summary(rows, thresholds=(0.5, 0.7))
    # Signed: 1, 2, 3, 5 and 6 (4 was not known, 7 never made).
    assert (got["prompts"], got["unknown"], got["retakes"]) == (7, 1, 0)
    assert (
        got["last"]
        == got["first"]
        == {
            "signed": 5,
            "one_cut": 2,
            "top1": 2,
            "top5": 3,
            "at": {"0.5": {"shown": 2, "right": 2}, "0.7": {"shown": 1, "right": 1}},
        }
    )


def test_an_answer_taken_back_stays_in_the_rows() -> None:
    events = [
        _prompt(1, 1000),
        _cut(1500, (9, 0.9)),  # a stray movement, taken for another sign
        _prompt(2, 2000),
        _key(S.RETAKE, 1, 2500),
        _prompt(1, 2500),
        _cut(3000, (1, 0.8)),
        _prompt(2, 3500),
        _cut(4000, (2, 0.6)),
    ]
    rows = S.attempts(events)
    assert [(r["n"], r["retaken"], r["outcome"], r["top"]) for r in rows] == [
        (1, True, "answered", [["G9", 0.9]]),
        (2, False, "open", []),
        (1, False, "answered", [["G1", 0.8]]),
        (2, False, "answered", [["G2", 0.6]]),
    ]
    got = S.summary(rows, thresholds=(0.5,))
    assert (got["prompts"], got["retakes"]) == (2, 1)
    assert got["last"]["top1"] == 2 and got["last"]["signed"] == 2
    # As if nothing could be taken back: the stray answer counts. Prompt 2 was not tried
    # while it stood open, so its first try is the one that was answered.
    assert got["first"] == {
        "signed": 2, "one_cut": 2, "top1": 1, "top5": 1, "at": {"0.5": {"shown": 2, "right": 1}},
    }  # fmt: skip


def test_a_session_is_scored_again_with_another_recogniser(tmp_path: Path) -> None:
    record = S.Recording(tmp_path, "S01", {})
    folder = record.start()
    record.prompt(1, "s:1", "A", "a.mp4", 0)
    record.cut(100, 300, [["s:2", "B", 0.9]])  # the recogniser of the recording was wrong
    record.prompt(2, "s:2", "B", "b.mp4", 400)
    record.key(S.NOT_CUT, 2, 900)
    record.finished(900)
    t_ms = np.arange(0, 1000, 100)
    np.savez(folder / "stream.npz", t_ms=t_ms, points=np.zeros((10, 99, 2), np.float32), aspect=1.5)

    class Other:
        """Cuts one sign in each prompt and names it right; one cut has no hands."""

        def __init__(self) -> None:
            self.fed: list[int] = []
            # Known when they have ended, and held only until they are taken.
            # The model knows a sign, two variants of another and an "other sign" class,
            # whose share the rows lack to 1.
            self.cuts: dict[int, tuple[int, int, np.ndarray | None]] = {
                300: (100, 300, np.array([0.7, 0.2, 0.05])),
                700: (500, 700, np.array([0.1, 0.4, 0.3])),
                800: (750, 800, None),
            }
            self.held: list[tuple[int, int, np.ndarray | None]] = []

        def feed(self, t: int, points: np.ndarray) -> None:
            self.fed.append(t)
            if t in self.cuts:
                self.held = [self.cuts[t]]  # holds the newest only

        def end(self) -> None:
            return None

        def take_cuts(self) -> list[tuple[int, int, np.ndarray | None]]:
            held, self.held = self.held, []
            return held

    other = Other()
    signs = ["s:1", "s:2", "s:3"]
    events, probs = S.rescore(folder, other, signs, ["A", "B(x)", "B(y)"], tmp_path / "probs.npz")
    assert other.fed == t_ms.tolist()
    assert sorted(probs) == [100, 500, 750] and probs[750] is None  # by the start of the cut
    rows = S.attempts(events)
    # The prompts and the key are the signer's; the cuts are the new recogniser's. The key
    # said that nothing was cut at the recording, which no longer holds.
    assert [(r["n"], r["outcome"], r["cuts"], r["top"][:1]) for r in rows] == [
        (1, "answered", 1, [["A", 0.7]]),
        (2, "answered", 2, [["B", 0.7]]),
    ]
    assert S.summary(rows, (0.5,))["last"]["top1"] == 2
    assert len(S.read_events(folder)) == 5  # the recording itself is left as it was
    # The variants of a sign are one sign: its likeliest variant, with what both have.
    assert events[-2]["top"] == [["s:2", "B(x)", 0.7], ["s:1", "A", 0.1]]
    # The whole answer to every cut is kept beside, for scoring within a part of the signs.
    with np.load(tmp_path / "probs.npz") as doc:
        assert doc["first_ms"].tolist() == [100, 500, 750] and doc["signs"].tolist() == signs
        assert doc["probs"].shape == (3, 3) and np.isnan(doc["probs"][2]).all()
        assert doc["probs"][1].tolist() == pytest.approx([0.1, 0.4, 0.3])


def test_a_session_is_counted_for_a_caller_that_listens_for_some_signs() -> None:
    signs = ["s:1", "s:2", "s:3"]
    # Prompts 1 and 2 are listened for; prompt 3 is a sign the caller should ignore.
    events = [
        _prompt(1, 1000),
        _cut(1500, (1, 0.5)),
        _prompt(2, 2000),
        _cut(2500, (1, 0.6)),  # taken for sign 1: an answer, and a wrong one
        _prompt(3, 3000),
        _cut(3500, (3, 0.7)),
        _prompt(1, 4000),
        _cut(4500),  # no hands in the first cut: not answered
        _cut(4700, (1, 0.9)),
        _prompt(2, 5000),
        _key(S.NOT_CUT, 2, 5900),
        _prompt(3, 6000),
        _key(S.UNKNOWN, 3, 6500),
    ]
    for e in events:  # two rounds: the second appearances are prompts 4 to 6
        if e["event"] in ("prompt", "key") and e["t"] >= 4000:
            e["n"] += 3
    probs: dict[int, np.ndarray | None] = {
        1500: np.array([0.5, 0.1, 0.3]),
        2500: np.array([0.6, 0.2, 0.1]),
        3500: np.array([0.2, 0.05, 0.7]),  # sign 3 left out: 0.2 of 0.3 for sign 1
        4500: None,
        4700: np.array([0.9, 0.0, 0.0]),
    }
    rows = S.attempts(events)
    assert [r["cut_ms"] for r in rows] == [1500, 2500, 3500, 4500, None, None]
    got = S.heard(rows, probs, signs, [0, 1], 0.3)
    none = {"outside_model": 0, "outside_model_answered": 0}  # every prompt is a model sign
    assert got["last"] == got["first"] == {
        "signed": 4, "one_cut": 2, "answered": 2, "right": 1, "outside": 1, "outside_answered": 1,
        **none,
    }  # fmt: skip
    # Strict: the sign that leads the outside prompt is not listened for, so no answer.
    assert S.heard(rows, probs, signs, [0, 1], 0.3, strict=True)["last"]["outside_answered"] == 0
    # It leads 0.7 to 0.2: a lead of 4 lets the answer through again.
    lenient = S.heard(rows, probs, signs, [0, 1], 0.3, strict=True, strict_lead=4)
    assert lenient["last"]["outside_answered"] == 1
    assert S.heard(rows, probs, signs, [0, 1], 0.7)["last"]["answered"] == 1
    twice = S.pooled([got, got])
    assert twice["last"]["signed"] == 8 and twice["first"]["right"] == 2
    # Round by round: the programme has three signs, so prompts 4 to 6 are the second time.
    by_round = S.heard(rows, probs, signs, [0, 1], 0.3, round_size=3)
    assert by_round["last"] == got["last"]
    assert [r["last"] for r in by_round["rounds"]] == [
        {"signed": 2, "one_cut": 2, "answered": 2, "right": 1, "outside": 1, "outside_answered": 1}
        | none,
        {"signed": 2, "one_cut": 0, "answered": 0, "right": 0, "outside": 0, "outside_answered": 0}
        | none,
    ]
    # A session that stopped after its first round adds nothing to the second.
    short = S.heard(rows[:3], probs, signs, [0, 1], 0.3, round_size=3)
    both = S.pooled([by_round, short])
    assert len(short["rounds"]) == 1 and [r["last"]["signed"] for r in both["rounds"]] == [4, 2]
    assert both["last"]["signed"] == 6 and "rounds" not in twice


def test_the_variants_of_a_sign_count_as_one_sign() -> None:
    # Three classes: two variants of KATSOA and VESI. The caller listens for KATSOA.
    signs, glosses = ["s:1", "s:2", "s:3"], ["KATSOA(O_eteen)", "KATSOA(O_taakse)", "VESI"]
    sign_of = sign_numbers(glosses)
    assert sign_of == [0, 0, 1]

    def prompt(n: int, k: int, t: int) -> dict[str, Any]:
        return {
            "event": "prompt",
            "n": n,
            "sign": signs[k],
            "gloss": glosses[k],
            "video": "v",
            "t": t,
        }

    def cut(first: int, row: list[float]) -> dict[str, Any]:
        return S.cut_event(first, first + 400, S.best_signs(np.array(row), signs, glosses))

    probs: dict[int, np.ndarray | None] = {
        1500: np.array([0.2, 0.7, 0.05]),  # asked forward, taken for back: the same sign
        2500: np.array([0.25, 0.2, 0.3]),  # no variant leads, the sign does (0.45 of 0.7)
        3500: np.array([0.3, 0.3, 0.2]),  # VESI is asked and KATSOA answered
    }
    events = [prompt(1, 0, 1000), prompt(2, 1, 2000), prompt(3, 2, 3000)]
    events += [cut(t, row.tolist()) for t, row in probs.items() if row is not None]
    rows = S.attempts(events)
    assert [r["top"][0] for r in rows] == [["KATSOA", 0.9], ["KATSOA", 0.45], ["KATSOA", 0.6]]
    assert S.summary(rows, (0.5,))["last"]["top1"] == 2
    got = S.heard(rows, probs, signs, [0, 1], 0.5, sign_of=sign_of)["last"]
    assert got == {
        "signed": 2, "one_cut": 2, "answered": 2, "right": 2, "outside": 1, "outside_answered": 1,
        "outside_model": 0, "outside_model_answered": 0,
    }  # fmt: skip
    # Each class a sign of its own: the first is a wrong answer and the second none.
    alone = S.heard(rows, probs, signs, [0, 1], 0.5)["last"]
    assert (alone["answered"], alone["right"]) == (1, 0)
    # A session recorded with the variants listed one by one is read the same way.
    old = [
        prompt(1, 0, 1000),
        S.cut_event(
            1500, 1900, [["s:2", glosses[1], 0.5], ["s:3", "VESI", 0.3], ["s:1", glosses[0], 0.2]]
        ),
    ]
    assert S.attempts(old)[0]["top"] == [["KATSOA", 0.7], ["VESI", 0.3]]


def test_rounds_are_told_from_the_session_as_it_is_recorded(tmp_path: Path) -> None:
    # A session as the demo writes it: the programme once in the header, its signs shown
    # in three rounds of their own order, prompts counted from 1.
    signs = ["s:1", "s:2", "s:3", "s:4"]
    programme = [[s, f"G{k}", f"{k}.mp4"] for k, s in enumerate(signs)]
    record = S.Recording(tmp_path, "S01", {"programme": programme, "rounds": 3})
    folder = record.start()
    shown = S.shuffled(programme, 3, S.programme_seed("S01", record.number()))
    probs: dict[int, np.ndarray | None] = {}
    for k, (sign, gloss, video) in enumerate(shown):
        record.prompt(k + 1, sign, gloss, video, k * 1000)
        row = np.eye(4)[signs.index(sign)] * 0.9
        assert record.cut(k * 1000 + 100, k * 1000 + 500, S.best_signs(row, signs, signs))
        probs[k * 1000 + 100] = row
    record.finished(12000)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    rows = S.attempts(S.read_events(folder))
    size = S.round_size(session, rows)
    assert size == 4
    got = S.heard(rows, probs, signs, [0, 1, 2], 0.3, round_size=size)
    # Every round holds every sign once: three listened for and one outside, each time.
    assert [
        (r["last"]["signed"], r["last"]["right"], r["last"]["outside"]) for r in got["rounds"]
    ] == [(3, 3, 1)] * 3
    assert sorted(r["sign"] for r in rows[4:8]) == signs
    # A header that does not fit the prompts cannot tell the rounds apart.
    with pytest.raises(DataFormatError, match="once a round"):
        S.round_size({**session, "rounds": 2}, rows)
    with pytest.raises(DataFormatError, match="once a round"):
        S.round_size({"programme": shown, "rounds": 1}, rows)
    assert S.round_size({}, rows) is None


def test_a_last_answer_taken_back_reopens_the_programme() -> None:
    events = [
        _prompt(1, 1000),
        _cut(1500, (9, 0.9)),  # a stray movement answered the last prompt
        {"event": "finished", "t": 2000},
        _key(S.RETAKE, 1, 2500),
        _prompt(1, 2500),
        _cut(3000, (1, 0.8)),  # and the session was closed before it was written as finished
    ]
    rows = S.attempts(events)
    assert [(r["retaken"], r["outcome"], r["top"]) for r in rows] == [
        (True, "answered", [["G9", 0.9]]),
        (False, "answered", [["G1", 0.8]]),
    ]


def test_signs_outside_the_model_are_counted_apart(tmp_path: Path) -> None:
    # Two signs of the model in the programme, the caller listens for the first; one sign
    # the model does not know follows after the last round.
    signs = ["s:1", "s:2"]
    programme = [["s:1", "G1", "1.mp4"], ["s:2", "G2", "2.mp4"]]
    outside = [["x:9", "VIERAS", "9.mp4"]]
    header = {"programme": programme, "rounds": 2, "outside": outside}
    record = S.Recording(tmp_path, "S01", header)
    folder = record.start()
    shown = [*programme, *programme, *outside]
    probs: dict[int, np.ndarray | None] = {}
    for k, (sign, gloss, video) in enumerate(shown):
        record.prompt(k + 1, sign, gloss, video, k * 1000)
        # Every prompt is taken for the first sign, the outside one too.
        row = np.array([0.8, 0.2])
        top = S.best_signs(row, signs, ["G1", "G2"])
        assert record.cut(k * 1000 + 100, k * 1000 + 500, top)
        probs[k * 1000 + 100] = row
    record.finished(6000)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    rows = S.attempts(S.read_events(folder))
    size = S.round_size(session, rows)
    assert size == 2
    got = S.heard(rows, probs, signs, [0], 0.3, round_size=size)
    assert got["last"] == {
        "signed": 2, "one_cut": 2, "answered": 2, "right": 2, "outside": 3,
        "outside_answered": 3, "outside_model": 1, "outside_model_answered": 1,
    }  # fmt: skip
    # The outside signs form a round of their own after the programme's.
    assert len(got["rounds"]) == 3
    assert got["rounds"][2]["last"]["outside_model"] == 1
    assert got["rounds"][2]["last"]["signed"] == 0
    assert S.pooled([got, got])["last"]["outside_model_answered"] == 2
    # Without the ids of the model the summary counts every prompt; with them the sign the
    # model cannot know is left out and counted apart.
    assert S.summary(rows)["last"]["signed"] == 5
    known = S.summary(rows, known=set(signs))
    assert known["outside_model"] == 1
    assert (known["last"]["signed"], known["last"]["top1"]) == (4, 2)
    # A header whose outside sign is also in the programme cannot tell the rounds apart.
    with pytest.raises(DataFormatError, match="once a round"):
        S.round_size({**session, "outside": [programme[0]]}, rows)
    with pytest.raises(DataFormatError, match="more signs outside"):
        many = [[f"x:{k}", f"X{k}", "x.mp4"] for k in range(3)]
        S.round_size({**session, "rounds": 3, "outside": many}, rows)
