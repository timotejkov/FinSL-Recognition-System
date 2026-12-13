"""The tagger: stream stores, frame tags, cutting signs and naming them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from finsl.errors import ConfigError, DataFormatError, InputMissingError
from finsl.model import features as F
from finsl.model import tagger as G
from finsl.model import train as T
from finsl.model.spot import spot_segments
from finsl.model.store import Store, build_stream_store, open_store

from .test_model import BACKEND, FPS, _corpus, _cv_store
from .test_spot import _dictionary

CFG = G.TaggerConfig(dim=32, layers=1, chunk=100, epochs=100, batch_size=8, reference_frames=25)


@pytest.fixture(scope="module")
def streams(tmp_path_factory: pytest.TempPathFactory) -> Store:
    tmp = tmp_path_factory.mktemp("streams")
    rows, cache = _corpus(tmp)
    # A token that is not a lexical sign is signing all the same.
    rows[0] = dict(rows[0], sign_id=None, category="pointing")
    doc = build_stream_store(
        rows, cache, tmp / "store", fps=FPS, margin_ms=400, backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )  # fmt: skip
    assert doc["source_kind"] == "stream" and doc["report"]["tokens"] == 90
    return open_store(tmp / "store")


def test_stream_store_holds_each_recording_with_all_its_tokens(streams: Store) -> None:
    assert len(streams.items) == 5
    item = streams.items[0]
    assert item["signer_id"] == "signer-0" and item["fold"] == 0
    # 18 tokens of 1 s, 0.4 s apart, from the first token on; the video ends 0.4 s after the last.
    assert item["length"] == 18 * 35 and len(item["tokens"]) == 18
    assert item["tokens"][0] == [0, 25, None, "pointing", None]
    assert item["tokens"][1][:4] == [35, 60, "signbank:101", "lexical"]
    wrist = F.SLICES["right_hand"].start
    clip = streams.clip(0)
    assert np.isfinite(clip[:25, wrist, 0]).all() and np.isnan(clip[25:35, wrist, 0]).all()


def test_tags_mark_where_tokens_begin_and_last() -> None:
    got = G.tags([[2, 5, "a", "lexical", None], [5, 7, None, "pointing", None], [9, 30, "b"]], 12)
    assert got.tolist() == [2, 2, 0, 1, 1, 0, 1, 2, 2, 0, 1, 1]
    # A wider begin tag is centred on the first frame and stays inside the stream and sign.
    assert G.tags([[0, 4], [6, 9]], 10, 3).tolist() == [0, 0, 1, 1, 2, 0, 0, 0, 1, 2]
    # The other hand of a sign, annotated inside it, begins nothing; a sign that only
    # overlaps the one before does.
    assert G.tags([[0, 6], [2, 5], [4, 8]], 9).tolist() == [0, 1, 1, 1, 0, 1, 1, 1, 2]


def test_reference_follows_the_shoulders_of_the_last_frames() -> None:
    pts = np.full((6, F.N_POINTS, 2), np.nan, np.float32)
    sl = F.SLICES["pose"].start
    ls, rs = sl + F.POSE_POINTS.index(F.L_SHOULDER), sl + F.POSE_POINTS.index(F.R_SHOULDER)
    for t, x in ((1, 0.0), (2, 2.0), (4, 4.0)):
        pts[t, ls], pts[t, rs] = (x + 0.5, 1.0), (x - 0.5, 1.0)
    centre, width = G.reference(pts, 2)
    assert np.isnan(centre[0]).all() and np.isnan(width[0])
    np.testing.assert_allclose(centre[:, 0][1:], [0.0, 1.0, 2.0, 4.0, 4.0])
    np.testing.assert_allclose(width[1:], 1.0)
    x = G.inputs(pts, 2)
    assert x.shape == (6, G.N_INPUTS) and np.isfinite(x).all() and not x[0].any()
    # Relative to the shoulders the left shoulder sits half a width out, whatever its place.
    assert x[1, 2 * ls] == x[4, 2 * ls] == 0.5


def test_decode_cuts_at_no_sign_and_at_begin_peaks() -> None:
    def probs(text: str) -> np.ndarray:
        rows = {"B": (0.9, 0.1, 0.0), "I": (0.1, 0.9, 0.0), "O": (0.0, 0.1, 0.9)}
        return np.array([rows[c] for c in text])

    assert G.decode(probs("OOBIIIOOO"), 0.5) == [(2, 6)]
    assert G.decode(probs("OBIIIBIIIO"), 0.5) == [(1, 5), (5, 9)]  # two signs without a pause
    assert G.decode(probs("OIIOOBIII"), 0.5) == [(5, 9)]  # two frames are no sign
    assert G.decode(probs("BIBIII"), 0.5) == [(0, 6)]  # a begin too soon after the start
    assert G.decode(probs("OBIIIBIIIO"), begin=0.95) == [(1, 9)]
    assert G.decode(np.zeros((0, 3)), 0.5) == []


def test_match_pairs_each_sign_once_by_overlap() -> None:
    truth = [(0, 10), (10, 20), (40, 50)]
    assert G.match([(1, 11), (12, 19), (30, 36)], truth) == 2
    assert G.match([(0, 10), (0, 9)], truth) == 1  # one token cannot be found twice
    assert G.match([(0, 30)], truth) == 0  # a cut over several signs is none of them
    assert G.match([], truth) == 0


def test_tagger_learns_to_cut_the_signs_of_an_unseen_signer(streams: Store, tmp_path: Path) -> None:
    report = G.fit_tagger(streams, CFG, tmp_path, holdout_fold=0)
    assert report["train_streams"] == 4 and report["holdout_fold"] == 0
    held = report["held_out"]
    assert held["streams"] == 1 and held["tokens"] == 18
    assert held["frame_accuracy"] > 0.9
    assert held["segments_by_begin_threshold"]["0.3"]["recall"] > 0.8
    tagger = G.load_tagger(tmp_path / "tagger.pt")
    assert tagger.begin == 0.3
    clip = streams.clip(0)
    assert tagger.probabilities(clip).shape == (len(clip), 3)
    # A stream is tagged the same whether it comes whole or goes on afterwards.
    np.testing.assert_allclose(
        tagger.probabilities(clip)[:200], tagger.probabilities(clip[:300])[:200], atol=1e-6
    )
    cuts = tagger.segments(clip)
    assert G.match(cuts, [(t[0], t[1]) for t in streams.items[0]["tokens"]]) >= 15
    # Without a held-out fold every stream is trained on and nothing is scored. Dictionary
    # clips come in as streams of one sign.
    quick = G.TaggerConfig(dim=8, layers=1, chunk=50, epochs=1, batch_size=2)
    report = G.fit_tagger(streams, quick, tmp_path / "all")
    assert report["held_out"] is None and report["dictionary_clips"] == 0
    dictionary = _dictionary(tmp_path / "dictionary")
    both = G.fit_tagger(streams, quick, tmp_path / "both", dictionary=dictionary)
    assert both["dictionary_clips"] == 12
    assert both["signing_share_trained"] < report["signing_share_trained"]
    with pytest.raises(DataFormatError, match="not a dictionary store"):
        G.fit_tagger(streams, quick, tmp_path / "bad", dictionary=streams)


def test_cut_signs_are_named_by_the_classifier(streams: Store, tmp_path: Path) -> None:
    G.fit_tagger(streams, CFG, tmp_path / "tagger", holdout_fold=0)
    tagger = G.load_tagger(tmp_path / "tagger" / "tagger.pt")
    _, _, corpus = _cv_store(tmp_path)
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    cfg = T.TrainConfig.from_dict(
        {"epochs": 15, "batch_size": 16, "warmup_epochs": 1,
         "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32}}
    )  # fmt: skip
    T.fit(corpus, vocab, {}, cfg, tmp_path / "model")
    model = T.load_model(tmp_path / "model" / "model.pt")
    found = spot_segments(tagger, model, streams.clip(1), threshold=0.0)
    truth = streams.items[1]["tokens"]
    right = sum(
        any(d.start < t[1] and d.at > t[0] and model.signs[d.sign] == t[2] for d in found)
        for t in truth
    )
    assert len(found) >= 15 and right >= 12
    assert spot_segments(tagger, model, streams.clip(1), threshold=1.1) == []


def test_tagger_refuses_what_it_cannot_use(streams: Store, tmp_path: Path) -> None:
    _, _, corpus = _cv_store(tmp_path)
    with pytest.raises(DataFormatError, match="not a stream store"):
        G.fit_tagger(corpus, CFG, tmp_path / "t")
    with pytest.raises(DataFormatError, match="none in the held-out fold"):
        G.fit_tagger(streams, CFG, tmp_path / "t", holdout_fold=9)
    with pytest.raises(ConfigError):
        G.TaggerConfig(delay=300)
    with pytest.raises(InputMissingError):
        G.load_tagger(tmp_path / "missing.pt")
    T.torch.save({"schema": "other"}, tmp_path / "bad.pt")
    with pytest.raises(DataFormatError, match="not a finsl"):
        G.load_tagger(tmp_path / "bad.pt")


def test_cli_builds_a_stream_store_and_trains_a_tagger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from finsl.cli import main
    from finsl.data.manifest import write_manifest

    rows, cache = _corpus(tmp_path)
    rows = [
        dict(r, source_version="1", video_path="v.mp4", camera_view="front", hands="right")
        for r in rows
    ]
    write_manifest(tmp_path / "manifest.jsonl", rows)
    store = ["model", "store", "streams", "--manifest", str(tmp_path / "manifest.jsonl"),
             "--cache", str(cache), "--out", str(tmp_path / "streams"), "--quiet"]  # fmt: skip
    assert main(store) == 0
    assert json.loads(capsys.readouterr().out)["items"] == 5
    fit = ["model", "tagger", "--streams", str(tmp_path / "streams"), "--out",
           str(tmp_path / "tagger"), "--epochs", "1", "--holdout-fold", "1", "--quiet"]  # fmt: skip
    assert main(fit) == 0
    assert json.loads(capsys.readouterr().out)["held_out"]["streams"] == 1
