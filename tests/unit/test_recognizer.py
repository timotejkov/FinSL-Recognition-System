"""The library interface: results for signs made one at a time."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import finsl
from finsl.errors import ConfigError, InputMissingError
from finsl.model import features
from finsl.model import tagger as G
from finsl.model import train as T
from finsl.model.spot import spot_segments
from finsl.model.store import Store, build_stream_store, open_store
from finsl.recognizer import RESULT_SCHEMA, Recognizer
from finsl.schemas_api import validate

from .test_model import BACKEND, FPS, _corpus, _cv_store
from .test_tagger import CFG

VOCAB = ["signbank:100", "signbank:101", "signbank:102"]


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Store]:
    """A fitted model, a fitted tagger and the recordings they are tried on."""
    tmp = tmp_path_factory.mktemp("library")
    rows, cache = _corpus(tmp)
    build_stream_store(
        rows, cache, tmp / "streams", fps=FPS, margin_ms=400, backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )  # fmt: skip
    streams = open_store(tmp / "streams")
    G.fit_tagger(streams, CFG, tmp / "tagger", holdout_fold=0)
    _, _, corpus = _cv_store(tmp)
    cfg = T.TrainConfig.from_dict(
        {"epochs": 15, "batch_size": 16, "warmup_epochs": 1,
         "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32}}
    )  # fmt: skip
    T.fit(corpus, VOCAB, {"signbank:101": "TIETÄÄ"}, cfg, tmp / "model")
    return tmp / "model" / "model.pt", tmp / "tagger" / "tagger.pt", streams


def test_signs_of_a_stream_come_back_as_result_documents(files: tuple[Path, Path, Store]) -> None:
    model_path, tagger_path, streams = files
    rec = finsl.Recognizer.load([model_path], tagger_path, min_confidence=0.0)
    clip = streams.clip(1)
    times = [k * 40 for k in range(len(clip))]
    results = rec.recognize_points(times, clip)
    # The same cuts and names as the recording gets when it is cut as a whole.
    whole = spot_segments(rec.tagger, rec.model, clip, threshold=0.0, single=True)
    assert len(results) == len(whole) > 0
    assert [r["candidates"][0]["sign_id"] for r in results] == [
        rec.model.signs[d.sign] for d in whole
    ]
    for r in results:
        validate(RESULT_SCHEMA, r)
        assert r["status"] == "recognised" and r["task"] == "isolated"
        assert r["segment"]["start_ms"] < r["segment"]["end_ms"] <= times[-1]
        p = [c["p"] for c in r["candidates"]]
        assert len(p) == 3 and p == sorted(p, reverse=True) and abs(sum(p) - 1) < 0.01
        assert 0.5 < r["quality"]["hands_visible"] <= 1.0  # the hands leave between signs
        assert r["model"]["signs"] == r["model"]["vocabulary"] == 3
        assert len(r["model"]["id"].split("+")) == 2 and not r["model"]["commercial_use"]
    assert {c["gloss"] for c in results[0]["candidates"]} >= {"TIETÄÄ"}
    # Frame by frame gives the same, and a second stream starts afresh.
    rec.reset()
    live = [r for t, p in zip(times, clip, strict=True) for r in rec.feed(t, p)] + rec.end()
    assert live == results and rec.end() == []


def test_the_caller_chooses_what_is_answered(files: tuple[Path, Path, Store]) -> None:
    model_path, tagger_path, streams = files
    clip = streams.clip(1)
    times = [k * 40 for k in range(len(clip))]
    rec = Recognizer.load([model_path], tagger_path, min_confidence=0.0)
    every = rec.recognize_points(times, clip)
    # Listening for one sign: every result names it or is unknown, and a movement the
    # model takes for another sign is unknown when the caller is strict.
    led = every[0]["candidates"][0]["sign_id"]
    other = next(s for s in VOCAB if s != led)
    rec.listen_for([other])
    one = rec.recognize_points(times, clip)
    assert all([c["sign_id"] for c in r["candidates"]] == [other] for r in one)
    assert all(r["model"]["vocabulary"] == 1 for r in one)
    assert one[0]["status"] == "recognised"
    rec.strict = True
    strict = rec.recognize_points(times, clip)
    for all_signs, heard in zip(every, strict, strict=True):
        leads = all_signs["candidates"][0]["sign_id"] == other
        assert heard["status"] == ("recognised" if leads else "unknown")
    assert strict[0]["status"] == "unknown"
    # A lead no sign can have: strict then refuses nothing more than without it.
    rec.strict_lead = 1e9
    assert [r["status"] for r in rec.recognize_points(times, clip)] == [r["status"] for r in one]
    for bad in (0.5, float("nan")):
        with pytest.raises(ConfigError, match="strict_lead"):
            rec.strict_lead = bad
    rec.strict_lead = 1.0
    # The first N signs of the model, and a threshold nothing reaches.
    rec.strict = False
    rec.listen_for(2)
    assert all(len(r["candidates"]) == 2 for r in rec.recognize_points(times, clip))
    rec.min_confidence = 1.0
    assert all(r["status"] == "unknown" for r in rec.recognize_points(times, clip))
    # Without hands a movement is cut all the same and has nothing to be named by.
    blind = clip.copy()
    blind[:, : features.SLICES["pose"].start] = np.nan
    for r in rec.recognize_points(times, blind):
        validate(RESULT_SCHEMA, r)
        assert r["status"] == "unknown" and r["candidates"] == [] and r["other_p"] is None
        assert r["quality"]["hands_visible"] == 0.0


def test_the_library_answers_as_a_recorded_test_is_scored(
    files: tuple[Path, Path, Store], tmp_path: Path
) -> None:
    from finsl import testset
    from finsl.model.spot import answer
    from finsl.stream import TagRecogniser, save_stream

    model_path, tagger_path, streams = files
    clip = streams.clip(1)
    times = [k * 40 for k in range(len(clip))]
    rec = Recognizer.load([model_path], tagger_path)
    record = testset.Recording(tmp_path, "S01", {})
    folder = record.start()
    record.prompt(1, rec.model.signs[0], rec.model.glosses[0], "a.mp4", 0)
    save_stream(folder, times, list(clip), 1.0, folder / "stream.npz")
    again = TagRecogniser(rec.model, rec.tagger, single=True)
    _, probs = testset.rescore(folder, again, rec.model.signs, rec.model.glosses)
    assert probs
    for vocabulary, threshold, strict in [(3, 0.0, False), (2, 0.5, False), (2, 0.3, True)]:
        rec.listen_for(vocabulary)
        rec.min_confidence, rec.strict = threshold, strict
        results = rec.recognize_points(times, clip)
        assert [r["segment"]["start_ms"] for r in results] == sorted(probs)
        for r in results:
            row = probs[r["segment"]["start_ms"]]
            assert row is not None
            said = answer(row, list(range(vocabulary)), threshold, strict)
            assert r["status"] == ("unknown" if said is None else "recognised")
            assert abs(r["other_p"] - (1 - row[:vocabulary].sum())) < 1e-3
            if said is not None:
                assert r["candidates"][0]["sign_id"] == rec.model.signs[said[0]]
                assert r["candidates"][0]["p"] == pytest.approx(said[1], abs=1e-4)


def test_the_variants_of_a_sign_are_answered_as_the_sign(files: tuple[Path, Path, Store]) -> None:
    from finsl.model.tagger import load_tagger

    model_path, tagger_path, _ = files
    model = T.load_models([model_path])
    model.glosses = ["KATSOA(O_eteen)", "TIETÄÄ", "KATSOA(O_taakse)"]
    rec = Recognizer(model, load_tagger(tagger_path), min_confidence=0.5)
    # The model is sure of the sign and not of its variant; the extra class has 0.1.
    probs = np.array([0.3, 0.2, 0.4])
    result = rec._result(0, 400, probs)
    validate(RESULT_SCHEMA, result)
    assert result["status"] == "recognised"
    assert result["model"]["signs"] == result["model"]["vocabulary"] == 2
    assert result["candidates"] == [
        {"sign": "KATSOA", "sign_id": VOCAB[2], "gloss": "KATSOA(O_taakse)", "p": 0.7},
        {"sign": "TIETÄÄ", "sign_id": VOCAB[1], "gloss": "TIETÄÄ", "p": 0.2},
    ]
    # The first sign of the model is KATSOA in both variants, and so is the sign that the
    # id of one of them names.
    for vocabulary in (1, [VOCAB[2]]):
        rec.listen_for(vocabulary)
        result = rec._result(0, 400, probs)
        assert result["model"]["vocabulary"] == 1 and result["other_p"] == 0.3
        assert [(c["sign"], c["p"]) for c in result["candidates"]] == [("KATSOA", 0.875)]
    with pytest.raises(ConfigError, match="2 signs"):
        rec.listen_for(3)


def test_pictures_go_through_the_landmark_backend(files: tuple[Path, Path, Store]) -> None:
    from collections.abc import Iterable, Iterator

    from finsl.stream import frame_points

    from .test_demo import _face, _signer_frames

    model_path, tagger_path, _ = files
    parts = _signer_frames(60, 1, np.random.default_rng(0))
    parts["face"] = _face(60, 1.0)

    class Backend:
        def stream(
            self, frames: Iterable[tuple[int, np.ndarray]]
        ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
            for i, (t, picture) in enumerate(frames):
                assert picture.shape == (64, 96, 3)
                yield t, {k: v[i] for k, v in parts.items()}

    rec = Recognizer.load([model_path], tagger_path, min_confidence=0.0)
    rec._backend = Backend()
    pictures = [(k * 40, np.zeros((64, 96, 3), np.uint8)) for k in range(60)]
    seen = [*rec._frames(pictures), *rec.end()]
    # The points are those of the picture's shape: x in picture heights (96 / 64).
    points = [frame_points({k: v[i] for k, v in parts.items()}, 1.5) for i in range(60)]
    assert seen == rec.recognize_points([t for t, _ in pictures], points)
    assert len(seen) == 1 and seen[0]["segment"]["end_ms"] <= 59 * 40


def test_landmark_settings_not_given_keep_their_defaults(files: tuple[Path, Path, Store]) -> None:
    from finsl.config import DEFAULTS

    model_path, tagger_path, _ = files
    # What the landmark backend reads when it is built for a video or the camera.
    assert Recognizer.load([model_path], tagger_path)._landmarks == DEFAULTS["landmarks"]
    rec = Recognizer.load([model_path], tagger_path, landmarks={"swap_hands": True})
    assert rec._landmarks == {**DEFAULTS["landmarks"], "swap_hands": True}
    assert DEFAULTS["landmarks"]["swap_hands"] is False  # the defaults are not changed


def test_the_recogniser_refuses_what_it_cannot_use(files: tuple[Path, Path, Store]) -> None:
    model_path, tagger_path, _ = files
    rec = Recognizer.load([model_path], tagger_path)
    for bad in (0, 4, [], ["signbank:100", "signbank:100"], ["signbank:999"]):
        with pytest.raises(ConfigError):
            rec.listen_for(bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="min_confidence"):
        Recognizer.load([model_path], tagger_path, min_confidence=1.5)
    with pytest.raises(ConfigError, match="min_signing"):
        Recognizer.load([model_path], tagger_path, min_signing=0)
    with pytest.raises(ConfigError, match="strict_lead"):
        Recognizer.load([model_path], tagger_path, strict=True, strict_lead=0.5)
    assert Recognizer.load([model_path], tagger_path, min_signing=0.3)._live.min_signing == 0.3
    with pytest.raises(ConfigError, match="at least one model"):
        Recognizer.load([], tagger_path)
    with pytest.raises(ConfigError, match="hand must be"):
        Recognizer.load([model_path], tagger_path, hand="both")
    with pytest.raises(InputMissingError):
        rec.recognize_video(model_path.parent / "none.mp4")
    with pytest.raises(AttributeError):
        _ = finsl.Recogniser  # type: ignore[attr-defined]


def test_a_letter_model_makes_the_recogniser_name_letters(
    files: tuple[Path, Path, Store], tmp_path: Path
) -> None:
    from finsl.model import letters as L

    from .test_letter_model import CFG as LETTER_CFG
    from .test_letter_model import HandUp, _session

    sessions = [_session(tmp_path, f"L0{i}-001", i, rounds=1) for i in (1, 2)]
    L.build_letter_store(sessions, HandUp(), tmp_path / "store", tagger_sha256="0" * 64)  # type: ignore[arg-type]
    L.fit_letters(open_store(tmp_path / "store"), tmp_path / "letters", LETTER_CFG)
    with pytest.raises(ConfigError, match="letter model learnt from cuts"):
        Recognizer.load_letters(tmp_path / "letters" / "letters.pt", files[1], min_signing=0.3)
    rec = Recognizer.load_letters(tmp_path / "letters" / "letters.pt", files[1], min_confidence=0)
    with np.load(sessions[0] / "stream.npz") as doc:
        t_ms, points = doc["t_ms"], doc["points"]
    results = rec.recognize_points(t_ms, points)
    named = [r for r in results if r["candidates"]]
    assert named
    for r in results:
        validate(RESULT_SCHEMA, r)
        assert r["task"] == "letters" and r["model"]["signs"] == r["model"]["vocabulary"] == 29
    for r in named:
        best = r["candidates"][0]
        assert best["sign_id"] == f"letter:{best['gloss']}" and best["gloss"] in L.ALPHABET
        assert r["status"] == "recognised" and r["other_p"] == 0
    # The caller can listen for some letters only, by number from A or by id.
    rec.listen_for(3)
    again = rec.recognize_points(t_ms, points)
    assert {c["gloss"] for r in again for c in r["candidates"]} <= {"A", "B", "C"}
    rec.listen_for(["letter:Ö"])
    with pytest.raises(ConfigError):
        rec.listen_for(["signbank:100"])
    # A tagger of another frame rate would hand the letter model cuts at the wrong speed.
    slower = dataclasses.replace(rec.model, fps=rec.model.fps / 2)
    with pytest.raises(ConfigError, match="frames a second"):
        Recognizer(slower, rec.tagger)
