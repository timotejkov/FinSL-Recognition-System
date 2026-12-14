"""The library interface: results for signs made one at a time."""

from __future__ import annotations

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
        assert r["status"] == "unknown" and r["candidates"] == []
        assert r["quality"]["hands_visible"] == 0.0


def test_pictures_go_through_the_landmark_backend(files: tuple[Path, Path, Store]) -> None:
    from collections.abc import Iterable, Iterator

    from finsl.demo import frame_points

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


def test_the_recogniser_refuses_what_it_cannot_use(files: tuple[Path, Path, Store]) -> None:
    model_path, tagger_path, _ = files
    rec = Recognizer.load([model_path], tagger_path)
    for bad in (0, 4, [], ["signbank:100", "signbank:100"], ["signbank:999"]):
        with pytest.raises(ConfigError):
            rec.listen_for(bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="min_confidence"):
        Recognizer.load([model_path], tagger_path, min_confidence=1.5)
    with pytest.raises(ConfigError, match="at least one model"):
        Recognizer.load([], tagger_path)
    with pytest.raises(ConfigError, match="hand must be"):
        Recognizer.load([model_path], tagger_path, hand="both")
    with pytest.raises(InputMissingError):
        rec.recognize_video(model_path.parent / "none.mp4")
    with pytest.raises(AttributeError):
        _ = finsl.Recogniser  # type: ignore[attr-defined]
