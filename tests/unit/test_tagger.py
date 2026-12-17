"""The tagger: stream stores, frame tags, cutting signs and naming them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from finsl.errors import ConfigError, DataFormatError, InputMissingError
from finsl.model import features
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
    wrist = features.SLICES["right_hand"].start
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
    pts = np.full((6, features.N_POINTS, 2), np.nan, np.float32)
    sl = features.SLICES["pose"].start
    ls, rs = (
        sl + features.POSE_POINTS.index(features.L_SHOULDER),
        sl + features.POSE_POINTS.index(features.R_SHOULDER),
    )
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
    # Signs made one at a time: a short stretch of no sign does not end the sign, the
    # pause does, and a begin peak does not split it.
    assert G.decode(probs("OIIIOIIIOOOIIIO"), 0.5, pause=3) == [(1, 8), (11, 14)]
    assert G.decode(probs("OIIIOIIIOOOIIIO"), 0.5, pause=1) == [(1, 4), (5, 8), (11, 14)]
    assert G.decode(probs("OBIIIBIIIOOO"), np.inf, pause=3) == [(1, 9)]
    assert G.decode(probs("OIIIO"), 0.5, pause=3) == [(1, 4)]  # the stream ends in the pause
    # A sign the tagger is not sure of: its frames are a sign only under a lower line.
    unsure = np.array([(0.0, 0.1, 0.9)] * 2 + [(0.05, 0.4, 0.55)] * 4 + [(0.0, 0.1, 0.9)] * 2)
    assert G.decode(unsure, 0.5) == []
    assert G.decode(unsure, 0.5, min_signing=0.3) == [(2, 6)]
    assert G.decode(probs("OOBIIIOOO"), 0.5, min_signing=0.3) == [(2, 6)]
    # Fed frame by frame, the cutter says when a sign has stopped and its pause runs.
    cutter, states = G.Cutter(np.inf, pause=3), []
    for row in probs("OIIIOIIOOOO"):
        cut = cutter.step(row)
        states.append(
            "cut" if cut else "pause" if cutter.pausing else "sign" if cutter.signing else ""
        )
    assert states == [
        "",
        "",
        "sign",
        "sign",
        "sign",
        "pause",
        "sign",
        "sign",
        "pause",
        "pause",
        "cut",
    ]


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


def test_cut_signs_are_named_by_the_classifier(
    streams: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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

    # The demo does the same on a camera stream, frame by frame.
    from finsl.cli import main
    from finsl.stream import TagRecogniser, replay, save_stream

    clip = streams.clip(1)
    live = TagRecogniser(model, tagger, min_confidence=0.0)
    assert live.doing == "no sign"
    results, rows, followed = [], [], False
    for k, points in enumerate(clip):
        r = live.feed(k * 40, points)  # a camera at the tagger's 25 frames a second
        followed |= live.signing
        row = live.trace(k * 40, points, None)
        rows += [row] if row is not None else []
        if r is not None:
            # Reported a third of a second after the sign ended, not later.
            assert live.last_segment is not None
            assert 0 < k * 40 - live.last_segment.end_ms <= (tagger.delay + 3) * 40
            results.append(r)
    while (r := live.end()) is not None:
        results.append(r)
    assert [r[0][0] for r in results] == [model.glosses[d.sign] for d in found]
    assert followed and live.confident(results[0]) and len(rows) > len(clip) - 12
    assert len(rows[0]["tags"]) == 3 and abs(sum(rows[0]["tags"]) - 1) < 0.01
    # Signs made one at a time are cut with a pause, on the camera as in a recording.
    alone = TagRecogniser(model, tagger, min_confidence=0.0, single=True)
    said = [r for k, p in enumerate(clip) if (r := alone.feed(k * 40, p)) is not None]
    while (r := alone.end()) is not None:
        said.append(r)
    whole = spot_segments(tagger, model, clip, threshold=0.0, single=True)
    assert [r[0][0] for r in said] == [model.glosses[d.sign] for d in whole]
    assert 0 < len(whole) <= len(found)
    with pytest.raises(ConfigError, match="begin does not apply"):
        tagger.segments(clip, begin=0.5, single=True)
    # A lower line for what counts as signing: the stream and the recording still agree,
    # and no frame that was part of a sign stops being one.
    low = TagRecogniser(model, tagger, min_confidence=0.0, single=True, min_signing=0.2)
    said = [r for k, p in enumerate(clip) if (r := low.feed(k * 40, p)) is not None]
    while (r := low.end()) is not None:
        said.append(r)
    lower = spot_segments(tagger, model, clip, threshold=0.0, single=True, min_signing=0.2)
    assert [r[0][0] for r in said] == [model.glosses[d.sign] for d in lower]

    def frames(single_cuts: list[tuple[int, int]]) -> set[int]:
        return {t for s0, s1 in single_cuts for t in range(s0, s1)}

    assert frames(tagger.segments(clip, single=True)) <= frames(
        tagger.segments(clip, single=True, min_signing=0.2)
    )
    with pytest.raises(ConfigError, match="min_signing"):
        TagRecogniser(model, tagger, min_signing=1.0)
    # A camera at another frame rate is brought to the tagger's: about the same signs.
    fast = TagRecogniser(model, tagger, min_confidence=0.0)
    stream = [(round(k * 1000 / 30), clip[int(k * 25 / 30)]) for k in range(len(clip) * 30 // 25)]
    n = sum(fast.feed(t, p) is not None for t, p in stream)
    assert abs(n - len(found)) <= 3
    path = save_stream(tmp_path / "log", [k * 40 for k in range(len(clip))], list(clip), 1.0)
    again = replay(TagRecogniser(model, tagger, min_confidence=0.0), path, lambda line: None)
    assert [r[0][0] for _, r in again] == [r[0][0] for r in results]
    # Hands that are never found give nothing to name.
    blind = TagRecogniser(model, tagger, min_confidence=0.0)
    no_hands = clip.copy()
    no_hands[:, : features.SLICES["pose"].start] = np.nan
    assert all(blind.feed(k * 40, p) is None for k, p in enumerate(no_hands))
    with pytest.raises(ConfigError, match="frame rates"):
        TagRecogniser(model, G.Tagger(tagger.net, 30.0, tagger.delay, 25, 0.3))
    with pytest.raises(ConfigError, match="hand must be"):
        TagRecogniser(model, tagger, hand="both")
    demo = ["demo", "--model", str(tmp_path / "model" / "model.pt"), "--replay", str(path)]
    assert main([*demo, "--tagger", str(tmp_path / "tagger" / "tagger.pt")]) == 0
    assert main([*demo, "--tagger", str(tmp_path / "none.pt")]) == 3
    # A recorded test session is measured again from its landmarks with these models: the
    # cuts are those of the recogniser for single signs, attributed to the stored prompts.
    import json

    from finsl import testset

    header = {"hand": "right", "programme": [[model.signs[0], model.glosses[0], "a.mp4"]]}
    record = testset.Recording(tmp_path / "sets", "S01", header)
    folder = record.start()
    record.prompt(1, model.signs[0], model.glosses[0], "a.mp4", 0)
    save_stream(folder, [k * 40 for k in range(len(clip))], list(clip), 1.0, folder / "stream.npz")
    files = ["--model", demo[2], "--tagger", str(tmp_path / "tagger" / "tagger.pt")]
    assert main(["demo", *files, "--rescore", str(folder)]) == 2  # not cut one at a time
    capsys.readouterr()
    assert main(["demo", *files, "--single-signs", "--probs", str(tmp_path / "p")]) == 2
    assert main(["demo", *files, "--single-signs", "--vocabulary", "2"]) == 2
    capsys.readouterr()
    scored = ["--single-signs", "--rescore", str(folder), "--probs", str(tmp_path / "p")]
    assert main(["demo", *files, *scored, "--vocabulary", "9"]) == 2  # more than the model has
    capsys.readouterr()
    listening = ["--vocabulary", str(len(model.signs)), "--min-confidence", "0"]
    assert main(["demo", *files, *scored, *listening]) == 0
    doc = json.loads(capsys.readouterr().out)
    (session,) = doc["sessions"]
    (row,) = session["attempts"]
    assert session["hand"] == "right" and row["cuts"] == len(whole)
    assert row["outcome"] == "answered"
    assert row["top"][0][0] == said[0][0][0]  # the sign by its name
    assert len(row["top"]) == min(5, len(model.signs))
    # A caller that listens for every sign at any confidence hears the first guess.
    right = int(row["top"][0][0] == model.glosses[0])
    assert doc["listening"] == {
        "vocabulary": len(model.signs),
        "variants": model.glosses,
        "threshold": 0.0,
        "strict": False,
        "strict_lead": 1.0,
    }
    assert doc["pooled"] == session["heard"] and doc["min_signing"] == 0.5
    assert session["heard"]["last"] == {
        "signed": 1, "one_cut": int(row["cuts"] == 1), "answered": 1, "right": right, "outside": 0, "outside_answered": 0,
        "outside_model": 0, "outside_model_answered": 0,
    }  # fmt: skip
    # Two sessions in one call are each cut from their own beginning: the same landmarks
    # give the same rows a second time, and the counts add up.
    import shutil

    shutil.copytree(folder, folder.with_name("S01-002"))
    both = ["--single-signs", "--rescore", str(folder), str(folder.with_name("S01-002"))]
    assert main(["demo", *files, *both, *listening]) == 0
    doc = json.loads(capsys.readouterr().out)
    one, two = doc["sessions"]
    assert (one["signer"], two["session"]) == ("S01", "S01-002")
    assert one["attempts"] == two["attempts"] == [row]
    assert doc["pooled"]["last"]["signed"] == 2
    # The programme of the session has one sign: one round each, counted apart as well.
    assert one["heard"]["rounds"] == [{k: one["heard"][k] for k in ("last", "first")}]
    assert [r["last"]["signed"] for r in doc["pooled"]["rounds"]] == [2]
    with np.load(tmp_path / "p" / "S01-001.npz") as kept:
        assert kept["probs"].shape == (len(whole), len(model.signs))
        assert kept["signs"].tolist() == model.signs
    # The lead softens --strict, so it goes with it and is recorded beside it.
    assert main(["demo", *files, *both, *listening, "--strict-lead", "2"]) == 2
    assert main(["demo", *files, "--single-signs", "--strict", "--strict-lead", "2"]) == 2
    capsys.readouterr()
    assert main(["demo", *files, *both, *listening, "--strict", "--strict-lead", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["listening"]["strict_lead"] == 2.0
    for bad in ("0.5", "nan"):
        with pytest.raises(SystemExit):
            main(["demo", *files, *both, *listening, "--strict", "--strict-lead", bad])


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


def test_a_stream_is_tagged_and_cut_frame_by_frame_as_a_clip_is() -> None:
    import torch

    from finsl.model.tagger import Cutter, Tagger, TaggerNet, TagStream, decode

    rng = np.random.default_rng(0)
    points = rng.normal(0.5, 0.1, (300, features.N_POINTS, 2)).astype(np.float32)
    points[rng.random(300) < 0.1, features.SLICES["right_hand"]] = np.nan
    points[:5, features.SLICES["pose"]] = np.nan  # nobody in the picture at first
    points[120:210, features.SLICES["pose"]] = (
        np.nan
    )  # and for longer than the reference looks back
    torch.manual_seed(0)
    tagger = Tagger(TaggerNet(16, 2).eval(), 25.0, 4, 75, 0.3)
    stream = TagStream(tagger)
    live = [stream.step(p) for p in points]
    assert live[:4] == [None] * 4
    whole = tagger.probabilities(points)
    np.testing.assert_allclose(np.array(live[4:]), whole[:-4], atol=1e-5)

    # Cutting: random tag probabilities with signs, pauses and begin peaks of every shape.
    for seed in range(300):
        r = np.random.default_rng(seed)
        n = int(r.integers(0, 60))
        probs = r.dirichlet([0.4, 1.0, 0.8], n)
        probs[r.random(n) < 0.5] = [0.05, 0.9, 0.05]
        for begin, min_frames, pause, line in (
            (0.5, 3, 1, 0.5),
            (0.3, 1, 1, 0.5),
            (0.5, 3, 4, 0.5),
            (np.inf, 3, 15, 0.5),
            (np.inf, 3, 15, 0.3),
            (0.5, 3, 1, 0.7),
        ):
            cutter = Cutter(begin, min_frames, pause, line)
            cuts = [cutter.step(p) for p in probs]
            given = [c for c in cuts if c is not None]
            # A sign is given with the frame after its end, or after the pause that ends
            # it, not later.
            assert all(t - 1 - c[1] in (0, pause - 1) for t, c in enumerate(cuts) if c is not None)
            whole = decode(probs, begin, min_frames, pause, line)
            assert given + cutter.end() == whole, (seed, begin, line)
            assert not cutter.signing and cutter.end() == []
