"""Finding signs in a stream with a "no sign" class: training examples, decoder, demo."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from finsl.demo import hand_note
from finsl.errors import ConfigError, DataFormatError, InputMissingError
from finsl.model import train as T
from finsl.model.segment import span_rule
from finsl.model.spot import (
    Decoder,
    answer,
    by_sign,
    first_signs,
    sign_numbers,
    spot,
    window_scores,
)
from finsl.model.store import Store, StoreWriter, open_store
from finsl.stream import Recogniser, Spotter, replay, save_stream

from .test_demo import _stream
from .test_model import _cv_store

VOCAB = ["signbank:100", "signbank:101"]  # signbank:102 is a sign the model does not know
CFG = T.TrainConfig.from_dict(
    {
        "epochs": 20,
        "batch_size": 16,
        "warmup_epochs": 1,
        "background": 1.0,
        "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32},
    }
)
REST, SIGN = 25, 30  # frames of rest around each sign and of the sign in _stream


def _dictionary(out: Path, reps: int = 4) -> Store:
    """Citation clips: rest, one sign, rest; the span is the sign."""
    w = StoreWriter(out, 25.0)
    for cls in range(3):
        for k in range(reps):
            frames = _stream([cls], sign_frames=SIGN, rest_frames=REST)
            w.add(
                np.stack([p for _, p in frames]),
                {
                    "clip_id": f"signbank:{cls}:{k}",
                    "label": f"signbank:{100 + cls}",
                    "source": "signbank",
                    "signer_id": None,
                    "fold": None,
                    "span": [REST, REST + SIGN],
                },
            )
    w.close({"source_kind": "dictionary", "context_ms": 0, "span_rule": span_rule()})
    return open_store(out)


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> tuple[Store, Store]:
    tmp = tmp_path_factory.mktemp("spot")
    _, _, corpus = _cv_store(tmp)
    return corpus, _dictionary(tmp / "dictionary")


@pytest.fixture(scope="module")
def model(stores: tuple[Store, Store], tmp_path_factory: pytest.TempPathFactory) -> T.SignModel:
    out = tmp_path_factory.mktemp("model")
    report = T.fit(stores[0], VOCAB, {}, CFG, out, dictionary=stores[1])
    # 60 corpus tokens and 8 dictionary clips of the two signs; as many "no sign" examples.
    assert report["train_clips"] == 136
    assert report["background_clips"] == {
        "rest_windows": 22,
        "part_windows": 22,
        "background_store_items": 0,
        "other_dictionary_signs": 4,
        "other_corpus_tokens": 20,
    }
    return T.load_model(out / "model.pt")


def test_background_examples_follow_the_rules_of_sign_examples(
    stores: tuple[Store, Store],
) -> None:
    corpus, dictionary = stores
    lab = {s: i for i, s in enumerate(VOCAB)}
    rng = np.random.default_rng(0)
    corpus.items[2]["fold"] = None  # a token of signbank:102 outside the folds
    try:
        examples, kinds = T.background_examples(corpus, dictionary, lab, 1000, CFG, rng)
    finally:
        corpus.items[2]["fold"] = 0
    assert all(e.label == 2 for e in examples)
    assert kinds == {
        "rest_windows": 333,
        "part_windows": 333,
        "background_store_items": 0,
        "other_dictionary_signs": 4,
        "other_corpus_tokens": 29,
    }
    for e in examples:
        item = e.store.items[e.index]
        # Rest and parts come from clips of every sign; a whole sign must be an unknown one.
        assert e.view in ("rest", "part") or item["label"] == "signbank:102"
        assert (e.store is dictionary) != (item["fold"] is not None)
        assert e.view == "sign" or e.store is dictionary
    # Without a dictionary store, every example is a corpus token.
    examples, kinds = T.background_examples(corpus, None, lab, 10, CFG, rng)
    assert set(kinds.values()) == {0, 10} and kinds["other_corpus_tokens"] == 10
    # A background store gives its own equal share, however many items it has to draw from.
    examples, kinds = T.background_examples(corpus, dictionary, lab, 40, CFG, rng, corpus)
    assert kinds == {
        "rest_windows": 10,
        "part_windows": 10,
        "background_store_items": 10,
        "other_dictionary_signs": 4,
        "other_corpus_tokens": 6,
    }
    examples, kinds = T.background_examples(corpus, None, lab, 10, CFG, rng, corpus)
    assert kinds["background_store_items"] == 5 and kinds["other_corpus_tokens"] == 5
    # Without the windows, the class is other signs only: the store and whole clips.
    whole = T.TrainConfig.from_dict({**CFG.to_dict(), "background_windows": False})
    examples, kinds = T.background_examples(corpus, dictionary, lab, 40, whole, rng, corpus)
    assert kinds == {
        "rest_windows": 0,
        "part_windows": 0,
        "background_store_items": 20,
        "other_dictionary_signs": 4,
        "other_corpus_tokens": 16,
    }
    assert all(e.view == "sign" for e in examples)
    with pytest.raises(ConfigError, match="leaves out"):
        T.TrainConfig(background=1.0, spot_windows=True, background_windows=False)


def test_spot_windows_are_cut_as_the_decoder_cuts_the_stream(
    stores: tuple[Store, Store], tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    # A corpus token: the shortest decoder length that holds it, within two frames of it.
    cuts = {T.stream_window((40, 50), 100, False, rng) for _ in range(300)}
    assert {hi - lo for lo, hi in cuts} == {12}
    assert {lo for lo, _ in cuts} == set(range(36, 43))
    # A dictionary clip: every length that holds the sign, kept inside the clip.
    cuts = {T.stream_window((25, 55), 80, True, rng) for _ in range(500)}
    assert {hi - lo for lo, hi in cuts} == {36, 48}
    assert all(lo >= 0 and hi <= 80 and lo <= 27 and hi >= 53 for lo, hi in cuts)
    assert T.stream_window((0, 20), 20, True, np.random.default_rng(1)) == (0, 20)
    cuts = {T.stream_window((2, 22), 40, True, rng) for _ in range(100)}
    assert {hi - lo for lo, hi in cuts} == {26, 36}  # 48 does not fit in the clip
    # A sign longer than the longest window: a window inside it.
    cuts = {T.stream_window((10, 80), 90, True, rng) for _ in range(300)}
    assert {hi - lo for lo, hi in cuts} == {48} and {lo for lo, _ in cuts} == set(range(10, 33))
    # No sign: windows in the rest, or over one end with at most a third of the sign.
    assert T.off_windows((25, 55), 80, "rest") == [
        (0, 13, 12), (55, 68, 12), (0, 7, 18), (55, 62, 18),
    ]  # fmt: skip
    for first, last, n in T.off_windows((25, 55), 80, "part"):
        for lo in (first, last):
            held = min(lo + n, 55) - max(lo, 25)
            assert lo >= 0 and lo + n <= 80 and 1 <= held <= 10
    assert {n for _, _, n in T.off_windows((25, 55), 80, "part")} == {12, 18, 26}
    assert T.off_windows((0, 2), 2, "part") == [] and T.off_windows((0, 80), 80, "rest") == []
    with pytest.raises(ConfigError, match="spot_windows needs"):
        T.TrainConfig(spot_windows=True)
    corpus, dictionary = stores
    cfg = T.TrainConfig.from_dict(
        {"background": 1, "spot_windows": True, "speed": [1, 1], "frame_drop": 0,
         "net": {"max_len": 48}}
    )  # fmt: skip
    for seed in range(20):
        rng = np.random.default_rng(seed)
        assert len(T.train_view(dictionary, 0, cfg, rng)) in (36, 48)
        assert len(T.train_view(dictionary, 0, cfg, rng, "rest")) in (12, 18)
        assert len(T.train_view(dictionary, 0, cfg, rng, "part")) in (12, 18, 26)
        assert len(T.train_view(corpus, 0, cfg, rng)) in T.SPOT_LENGTHS
    _, kinds = T.background_examples(
        corpus, dictionary, {s: i for i, s in enumerate(VOCAB)}, 30, cfg, rng
    )
    assert kinds["rest_windows"] == kinds["part_windows"] == 10
    quick = T.TrainConfig.from_dict({**CFG.to_dict(), "epochs": 1, "spot_windows": True})
    report = T.fit(corpus, VOCAB, {}, quick, tmp_path, dictionary=dictionary)
    assert report["config"]["spot_windows"] and T.load_model(tmp_path / "model.pt").background
    # The file names the window lengths to slide the model at; older files mean the defaults.
    doc = T.torch.load(tmp_path / "model.pt", weights_only=True)
    assert doc["spot_lengths"] == list(T.SPOT_LENGTHS)
    T.torch.save({**doc, "spot_lengths": [12, 24]}, tmp_path / "model.pt")
    assert T.load_model(tmp_path / "model.pt").spot_lengths == (12, 24)
    del doc["spot_lengths"]
    T.torch.save(doc, tmp_path / "model.pt")
    assert T.load_model(tmp_path / "model.pt").spot_lengths == T.SPOT_LENGTHS


def test_rest_and_part_windows_do_not_show_the_sign(stores: tuple[Store, Store]) -> None:
    assert T.rest_sides((25, 55), 80, 12) == [(0, 25), (55, 80)]
    assert T.rest_sides((5, 55), 80, 12) == [(55, 80)]
    assert T.rest_sides((5, 75), 80, 12) == []
    dictionary = stores[1]
    still = T.TrainConfig.from_dict(
        {"speed": [1, 1], "scale": [1, 1], "stretch": [1, 1], "rotate_deg": 0, "shift": 0,
         "frame_drop": 0, "hand_drop": 0, "net": {"max_len": 32}}
    )  # fmt: skip
    clip = dictionary.clip(0)
    wrist = T.features.SLICES["right_hand"].start
    for seed in range(20):
        view = T.train_view(dictionary, 0, still, np.random.default_rng(seed), "rest")
        assert 12 <= len(view) <= REST
        # At rest the hand does not move; in the sign it does.
        assert np.ptp(view[:, wrist], axis=0).max() < 0.1
        assert len(T.train_view(dictionary, 0, still, np.random.default_rng(seed), "part")) >= 12
    sign = T._window(clip, REST, REST + SIGN, None)
    assert np.ptp(sign[:, wrist], axis=0).max() > 0.1
    # A part window is at most half as long as the sign, reaches at most half out of it
    # and stays on one side of its middle.
    rng = np.random.default_rng(0)
    cuts = {T.part_window((25, 55), 80, 12, rng) or (0, 0) for _ in range(500)}
    for lo, hi in cuts:
        assert 12 <= hi - lo <= 15 and lo >= 25 - 7 and hi <= 55 + 7
        assert hi <= 40 or lo >= 40
    assert {lo for lo, _ in cuts} >= {18, 28, 40, 49}
    assert T.part_window((25, 48), 80, 12, rng) is None
    assert {T.part_window((0, 24), 24, 12, rng) for _ in range(20)} == {(0, 12), (12, 24)}
    short = dict(dictionary.items[0], span=[25, 40])
    dictionary.items[0], kept = short, dictionary.items[0]
    try:
        with pytest.raises(DataFormatError, match="too short"):
            T.train_view(dictionary, 0, still, rng, "part")
    finally:
        dictionary.items[0] = kept


def test_background_is_a_setting_of_the_final_fit_only(
    stores: tuple[Store, Store], tmp_path: Path
) -> None:
    corpus, dictionary = stores
    with pytest.raises(ConfigError, match="0 or more"):
        T.TrainConfig(background=-1)
    with pytest.raises(ConfigError, match="final fit"):
        T.cross_validate(corpus, VOCAB, CFG, tmp_path / "cv", seeds=[0], arms={"scratch": None})
    with pytest.raises(ConfigError, match="final fit"):
        T.pretrain(corpus, CFG, tmp_path / "pre")
    off = T.TrainConfig()
    with pytest.raises(ConfigError, match="background setting"):
        T.fit(corpus, VOCAB, {}, off, tmp_path / "m", background_store=corpus)
    with pytest.raises(DataFormatError, match="not a corpus store"):
        T.fit(corpus, VOCAB, {}, CFG, tmp_path / "m", background_store=dictionary)
    with pytest.raises(DataFormatError, match="background class"):
        T.fit(corpus, [*VOCAB, "signbank:102"], {}, CFG, tmp_path / "m")
    # At 0 the setting leaves the fingerprint of earlier runs as it was.
    a = T.run_fingerprint(corpus, VOCAB, off, None, None)
    assert (
        a["train_config_sha256"]
        != T.run_fingerprint(corpus, VOCAB, CFG, None, None)["train_config_sha256"]
    )
    assert "background" in CFG.to_dict()


def test_the_model_gives_the_rest_of_the_probability_to_no_sign(model: T.SignModel) -> None:
    assert model.background and model.signs == VOCAB
    assert not T.SignModel(model.net, 25.0, 12, VOCAB, VOCAB, model.log_prior).background
    assert model.net.head.out_features == 3
    stream = np.stack([p for _, p in _stream([0], sign_frames=SIGN, rest_frames=2 * REST)])
    # Windows that end before the sign, in the middle of it, with it, and in the rest after.
    ends = [2 * REST, 2 * REST + SIGN // 2, 2 * REST + SIGN, 4 * REST + SIGN]
    scores, lengths = window_scores(model, stream, ends)
    assert scores.shape == (4, 2) and (scores <= 1).all()
    assert scores[2].argmax() == 0 and scores[2, 0] > 0.5
    assert (scores[[0, 3]].sum(axis=1) < 0.2).all() and scores[1, 0] < scores[2, 0]
    assert 26 <= lengths[2, 0] <= 36  # the window that holds the sign
    no_hands = stream.copy()
    no_hands[:, : T.features.SLICES["pose"].start] = np.nan
    assert not window_scores(model, no_hands, ends)[0].any()
    assert model.probabilities([]).shape == (0, 2)


def test_signs_are_found_in_a_stream_without_any_marks(model: T.SignModel) -> None:
    # Sign 1 begins like sign 0 (a longer arc of the same circle): the parts of it that
    # look like sign 0 are not reported, nor are the rests.
    stream = np.stack([p for _, p in _stream([1, 0, 1], sign_frames=SIGN, rest_frames=REST)])
    found = spot(model, stream)
    assert [d.sign for d in found] == [1, 0, 1]
    for k, d in enumerate(found):
        sign = REST + k * (REST + SIGN)  # its first frame
        assert sign - 6 <= d.start < sign + SIGN // 2 < d.at <= sign + SIGN + 9
        assert d.prob >= 0.5 and d.first <= d.at <= d.last
    assert spot(model, stream[:5]) == []


def _decode(dec: Decoder, steps: list[tuple[list[float], int]]) -> dict[int, tuple]:
    """Feed (scores, window length of the leading sign) per step; what came out at which."""
    out = {}
    for at, (scores, n) in enumerate(steps):
        d = dec.step(at, np.array(scores), np.array([n, n]))
        if d is not None:
            out[at] = (d.sign, d.prob, d.start, d.at)
    return out


def test_decoder_reports_a_sign_once_after_it_stops_leading() -> None:
    dec = Decoder(threshold=0.5, min_steps=2, hold=2)
    steps = [
        ([0.1, 0.0], 2),
        ([0.6, 0.1], 2),
        ([0.9, 0.0], 2),  # the best step of sign 0: its window is steps 0 to 2
        ([0.7, 0.2], 2),
        ([0.2, 0.1], 2),
        ([0.0, 0.8], 2),  # one step only: no sign
        ([0.1, 0.1], 2),
        ([0.2, 0.1], 2),  # two steps without another candidate: sign 0 is reported
        ([0.1, 0.1], 2),
    ]
    assert _decode(dec, steps) == {7: (0, 0.9, 0, 2)}
    assert dec.end() == [] and dec.leading is None


def test_decoder_keeps_the_longer_of_two_signs_in_the_same_place() -> None:
    quiet = ([0.0, 0.0], 2)
    # Sign 0 on a short window, then sign 1 on a window that covers it: sign 0 was a part.
    part_then_whole = [([0.8, 0.0], 3), ([0.9, 0.0], 3), ([0.1, 0.7], 6), ([0.0, 0.8], 8)]
    dec = Decoder(hold=2)
    assert _decode(dec, [quiet, quiet, *part_then_whole, quiet, quiet, quiet]) == {
        7: (1, 0.8, -3, 5)
    }
    # The other way round, the short one after the long one gives way as well.
    dec = Decoder(hold=2)
    whole_then_part = [([0.0, 0.7], 6), ([0.0, 0.8], 6), ([0.9, 0.0], 3), ([0.9, 0.0], 3)]
    assert _decode(dec, [*whole_then_part, quiet, quiet, quiet]) == {5: (1, 0.8, -5, 1)}
    # Two signs one after the other, on windows that do not share much: both are reported,
    # the first as soon as the second is a candidate.
    dec = Decoder(hold=2)
    one_then_other = [([0.8, 0.0], 2), ([0.9, 0.0], 2), ([0.0, 0.8], 2), ([0.0, 0.9], 2)]
    assert _decode(dec, [*one_then_other, quiet]) == {4: (0, 0.9, -1, 1)}
    assert dec.leading is None
    assert [(d.sign, d.at) for d in dec.end()] == [(1, 3)]
    # At the end of the input, a sign that still leads and one that is held both come out.
    dec = Decoder(hold=5)
    assert _decode(dec, [*one_then_other[:2], quiet, *one_then_other[2:]]) == {}
    assert dec.leading == 1
    assert [d.sign for d in dec.end()] == [0, 1] and dec.end() == []
    # In times: a window of 3 frames of 40 ms that ends at 1000 ms starts at 880 ms.
    dec = Decoder(frame=40.0, min_steps=1)
    assert dec.step(1000, np.array([0.9, 0.0]), np.array([3, 3])) is None
    assert [(d.start, d.at) for d in dec.end()] == [(880.0, 1000)]


def test_the_demo_finds_signs_itself_with_a_background_model(
    model: T.SignModel, tmp_path: Path
) -> None:
    stream = _stream([1, 0, 1], sign_frames=36, rest_frames=30)  # at the camera's 30 fps
    spotter = Spotter(model)
    assert spotter.doing == "watching" and not spotter.signing
    found, rows, led = [], [], False
    for t, p in stream:
        result = spotter.feed(t, p)
        led |= spotter.signing
        row = spotter.trace(t, p, None)
        if row is not None:
            rows.append(row)
        if result is not None:
            assert spotter.confident(result) and spotter.last_segment is not None
            assert spotter.last_segment.end_ms <= t
            assert 400 < spotter.last_segment.end_ms - spotter.last_segment.start_ms < 2000
            found.append(result[0][0])
    last = spotter.end()  # the stream ends a second after the last sign
    found += [last[0][0]] if last is not None else []
    assert found == ["signbank:101", "signbank:100", "signbank:101"]
    assert led and spotter.end() is None
    # A step about every 120 ms, each saying what the newest stretch looked like.
    assert len(stream) / 5 < len(rows) < len(stream) / 3
    assert {"t", "top", "p", "problem"} == set(rows[0])
    assert all(r["top"] in model.glosses and 0 <= r["p"] <= 1 for r in rows)
    assert spotter.doing == "no sign"

    # The saved landmark stream gives the same signs again.
    path = save_stream(tmp_path, [t for t, _ in stream], [p for _, p in stream], 1.0)
    assert path.name == "stream-001.npz"
    said: list[str] = []
    again = replay(Spotter(model), path, said.append)
    assert [r[0][0] for _, r in again] == found and len(said) == 3
    assert [t for t, _ in again] == sorted(t for t, _ in again)
    assert "signbank:101" in said[0] and said[0].lstrip()[0].isdigit()
    assert save_stream(tmp_path, [0], [stream[0][1]], 1.0).name == "stream-002.npz"


def test_cli_fits_a_background_model_and_replays_a_stream(
    stores: tuple[Store, Store], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import yaml

    from finsl.cli import main

    corpus, dictionary = stores
    audit = {
        "candidates": [{"rank": k, "sign_id": s, "gloss": f"G{k}"} for k, s in enumerate(VOCAB)]
    }
    (tmp_path / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    settings = {**CFG.to_dict(), "background": 0.0, "epochs": 2}
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    fit = ["model", "fit", "--store", str(corpus.root), "--audit", str(tmp_path / "audit.json"),
           "--vocabulary-size", "2", "--train-config", str(tmp_path / "train.yaml"), "--quiet",
           "--dictionary-store", str(dictionary.root)]  # fmt: skip
    assert main([*fit, "--out", str(tmp_path / "m"), "--background", "0.5"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert sum(report["background_clips"].values()) == 34 and report["config"]["background"] == 0.5
    model = T.load_model(tmp_path / "m" / "model.pt")
    assert model.background and model.glosses == ["G0", "G1"]
    # A store to take examples from without the setting is a mistake, not ignored.
    assert main([*fit, "--out", str(tmp_path / "n"), "--background-store", str(corpus.root)]) == 2
    capsys.readouterr()
    # Decoder windows are a setting of the "no sign" class too; with it, the store has a share.
    assert main([*fit, "--out", str(tmp_path / "n"), "--spot-windows"]) == 2
    capsys.readouterr()
    spot_fit = [*fit, "--background", "0.5", "--background-store", str(corpus.root)]
    assert main([*spot_fit, "--out", str(tmp_path / "s"), "--spot-windows"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["config"]["spot_windows"] and report["background_clips"] == {
        "rest_windows": 8,
        "part_windows": 8,
        "background_store_items": 8,
        "other_dictionary_signs": 4,
        "other_corpus_tokens": 6,
    }
    stream = _stream([0], sign_frames=36, rest_frames=30)
    path = save_stream(tmp_path / "log", [t for t, _ in stream], [p for _, p in stream], 1.0)
    replayed = ["demo", "--model", str(tmp_path / "m" / "model.pt"), "--replay", str(path)]
    assert main(replayed) == 0
    assert main([*replayed, "--log", str(tmp_path / "log")]) == 2


def test_several_fits_of_a_model_are_averaged(
    model: T.SignModel, stores: tuple[Store, Store], tmp_path: Path
) -> None:
    from dataclasses import replace

    from finsl.cli import main

    short = replace(CFG, epochs=2)
    T.fit(stores[0], VOCAB, {}, short, tmp_path / "a", dictionary=stores[1], seed=1)
    T.fit(stores[0], VOCAB, {}, short, tmp_path / "b", dictionary=stores[1], seed=2)
    T.fit(stores[0], VOCAB, {}, replace(short, background=0.0), tmp_path / "plain")
    T.fit(stores[0], VOCAB[::-1], {}, short, tmp_path / "other", dictionary=stores[1])
    a, b = tmp_path / "a" / "model.pt", tmp_path / "b" / "model.pt"
    both = T.load_models([a, b])
    assert both.background and len(both.more) == 1
    views = [T.eval_view(stores[0], i, 32, 12) for i in range(4)]
    single = [T.load_model(p).probabilities(views) for p in (a, b)]
    np.testing.assert_allclose(both.probabilities(views), (single[0] + single[1]) / 2)
    np.testing.assert_allclose(T.load_models([a]).probabilities(views), single[0])
    assert len(spot(both, np.stack([p for _, p in _stream([1])]))) <= 2  # it runs as one model
    for wrong in ("plain", "other"):
        with pytest.raises(ConfigError, match="not another fit"):
            T.load_models([a, tmp_path / wrong / "model.pt"])
    assert main(["demo", "--model", str(a), str(tmp_path / "plain" / "model.pt")]) == 2


def test_replay_and_spotter_refuse_what_they_cannot_use(model: T.SignModel, tmp_path: Path) -> None:
    from finsl.cli import main

    with pytest.raises(InputMissingError):
        replay(Spotter(model), tmp_path / "none.npz")
    np.savez(tmp_path / "other.npz", a=np.zeros(1))
    with pytest.raises(DataFormatError, match="not a stream"):
        replay(Spotter(model), tmp_path / "other.npz")
    with pytest.raises(ConfigError, match="hand must be"):
        Spotter(model, hand="both")
    plain = T.SignModel(model.net, 25.0, 12, VOCAB, VOCAB, model.log_prior)
    with pytest.raises(ConfigError, match="no sign"):
        Spotter(plain)
    assert isinstance(Recogniser(plain).doing, str)
    for extra in (["--video", "x.mp4"], ["--camera", "1"]):
        with pytest.raises(SystemExit):
            main(["demo", "--model", "m.pt", "--replay", "s.npz", *extra])


def test_recognition_takes_the_signer_as_right_handed_unless_told(model: T.SignModel) -> None:
    from finsl.cli import build_parser

    left = np.stack([p for _, p in _stream([0], left_dominant=True, sign_frames=SIGN)])
    span = (15, 15 + SIGN)
    by_default = model.classify(left, span)
    assert by_default is not None
    np.testing.assert_array_equal(by_default, model.classify(left, span, False))
    # Letting the motion decide mirrors this left-handed sign; the default does not.
    assert not np.allclose(by_default, model.classify(left, span, None))
    assert Recogniser(model).hand == "right"
    assert build_parser().parse_args(["demo", "--model", "m.pt"]).hand == "right"


def test_a_model_trained_on_both_views_is_never_mirrored(
    stores: tuple[Store, Store], tmp_path: Path
) -> None:
    corpus, dictionary = stores
    cfg = T.TrainConfig.from_dict(
        {**CFG.to_dict(), "background": 0.0, "epochs": 30, "both_views": True}
    )
    report = T.fit(corpus, VOCAB, {}, cfg, tmp_path, dictionary=dictionary)
    assert report["config"]["both_views"]
    model = T.load_model(tmp_path / "model.pt")
    assert model.both_views
    right = np.stack([p for _, p in _stream([0], sign_frames=SIGN)])
    left = np.stack([p for _, p in _stream([0], left_dominant=True, sign_frames=SIGN)])
    span = (15, 15 + SIGN)
    for clip in (right, left):
        probs = model.classify(clip, span)
        assert probs is not None and int(np.argmax(probs)) == 0
        # No setting changes what the model is shown.
        np.testing.assert_array_equal(probs, model.classify(clip, span, True))
        np.testing.assert_array_equal(probs, model.classify(clip, span, None))
    # Training sees both orientations of a clip.
    still = T.TrainConfig.from_dict(
        {"both_views": True, "speed": [1, 1], "scale": [1, 1], "stretch": [1, 1],
         "rotate_deg": 0, "shift": 0, "frame_drop": 0, "hand_drop": 0, "boundary_jitter": 0,
         "net": {"max_len": 32}}
    )  # fmt: skip
    views = {T.train_view(corpus, 0, still, np.random.default_rng(k)).tobytes() for k in range(12)}
    assert len(views) == 2
    for refused in (T.cross_validate, T.pretrain):
        with pytest.raises(ConfigError, match="both_views is for a final fit"):
            if refused is T.pretrain:
                T.pretrain(corpus, cfg, tmp_path / "p")
            else:
                T.cross_validate(corpus, VOCAB, cfg, tmp_path / "cv", seeds=[0], arms={"s": None})


def test_dictionary_clips_can_be_shown_several_times_an_epoch(
    stores: tuple[Store, Store], tmp_path: Path
) -> None:
    corpus, dictionary = stores
    base = {**CFG.to_dict(), "background": 0.0, "epochs": 1}
    once = T.fit(corpus, VOCAB, {}, T.TrainConfig.from_dict(base), tmp_path / "1", dictionary=dictionary)  # fmt: skip
    cfg = T.TrainConfig.from_dict({**base, "dictionary_repeat": 5})
    more = T.fit(corpus, VOCAB, {}, cfg, tmp_path / "5", dictionary=dictionary)
    clips = once["dictionary_clips"]
    assert clips > 0 and more["dictionary_clips"] == clips and more["dictionary_repeat"] == 5
    assert more["train_clips"] == once["train_clips"] + 4 * clips
    assert once["fingerprint"] != more["fingerprint"]
    with pytest.raises(ConfigError, match="1 or more"):
        T.TrainConfig.from_dict({"dictionary_repeat": 0})
    for refused in (T.cross_validate, T.pretrain):
        with pytest.raises(ConfigError, match="dictionary_repeat is for a final fit"):
            if refused is T.pretrain:
                T.pretrain(corpus, cfg, tmp_path / "p")
            else:
                T.cross_validate(corpus, VOCAB, cfg, tmp_path / "cv", seeds=[0], arms={"s": None})


def _other_language(out: Path, signs: int = 2, clips: int = 3) -> Store:
    """Single signs of another sign language, with labels of their own."""
    w = StoreWriter(out, 25.0)
    for cls in range(signs):
        for k in range(clips):
            frames = _stream([cls], sign_frames=SIGN, rest_frames=REST)
            w.add(
                np.stack([p for _, p in frames]),
                {
                    "clip_id": f"other:{cls}:{k}",
                    "label": f"other:{cls}",
                    "source": "other",
                    "signer_id": None,
                    "fold": None,
                    "span": [REST, REST + SIGN],
                },
            )
    w.close({"source_kind": "dictionary", "context_ms": 0, "span_rule": span_rule()})
    return open_store(out)


def test_a_second_task_is_trained_alongside_and_not_saved(
    stores: tuple[Store, Store], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import torch
    import yaml

    from finsl.cli import main

    corpus, dictionary = stores
    cfg = T.TrainConfig.from_dict({**CFG.to_dict(), "background": 0.5, "epochs": 2})
    plain = T.fit(corpus, VOCAB, {}, cfg, tmp_path / "plain", dictionary=dictionary)
    first, second = _other_language(tmp_path / "a"), _other_language(tmp_path / "b", 3, 2)
    tasks = [first, second]
    joint = T.fit(
        corpus, VOCAB, {}, cfg, tmp_path / "joint", dictionary=dictionary, aux_stores=tasks
    )
    # Every clip of each task is an example once an epoch; the share of "no sign" examples
    # and the class counts are those of the model's own examples.
    assert joint["train_clips"] == plain["train_clips"] + 6 + 6
    assert joint["background_clips"] == plain["background_clips"]
    assert [(t["items"], t["classes"]) for t in joint["second_tasks"]] == [(6, 2), (6, 3)]
    assert joint["second_tasks"][0]["store_sha256"] and plain["second_tasks"] == []
    # The report names a task's store by its hash, not by a path on the machine that trained.
    assert set(joint["second_tasks"][0]) == {"store_sha256", "items", "classes"}
    # The file is the same kind of model: no extra output layers, the same outputs.
    saved = [torch.load(tmp_path / d / "model.pt", weights_only=True) for d in ("plain", "joint")]
    assert saved[0]["state"].keys() == saved[1]["state"].keys()
    assert saved[0]["class_counts"] == saved[1]["class_counts"]
    a, b = (T.load_model(tmp_path / d / "model.pt") for d in ("plain", "joint"))
    assert a.signs == b.signs and b.net.head.out_features == len(VOCAB) + 1
    assert not hasattr(b.net, "aux_heads")
    # A store of another feature layout is refused.
    odd = dataclasses.replace(first, meta={**first.meta, "layout": {"other": True}})
    with pytest.raises(DataFormatError, match="layout"):
        T.fit(corpus, VOCAB, {}, cfg, tmp_path / "odd", dictionary=dictionary, aux_stores=[odd])
    # The command line takes the option once per task.
    audit = {"candidates": [{"rank": k, "sign_id": s, "gloss": s} for k, s in enumerate(VOCAB)]}
    (tmp_path / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    command = ["model", "fit", "--store", str(corpus.root), "--audit", str(tmp_path / "audit.json"),
               "--vocabulary-size", "2", "--train-config", str(tmp_path / "train.yaml"), "--quiet",
               "--dictionary-store", str(dictionary.root), "--aux-store", str(first.root),
               "--aux-store", str(second.root), "--out", str(tmp_path / "cli")]  # fmt: skip
    assert main(command) == 0
    assert [t["items"] for t in json.loads(capsys.readouterr().out)["second_tasks"]] == [6, 6]


def test_the_status_line_names_the_hand_the_signer_is_taken_to_have(model: T.SignModel) -> None:
    assert hand_note(model, "right") == "right-handed"
    assert hand_note(model, "left") == "left-handed"
    assert hand_note(model, "auto") == "hand: auto"
    # A model trained on both orientations is shown every sign as it is made.
    assert hand_note(dataclasses.replace(model, both_views=True), "left") == "either hand"


def test_a_sign_cut_in_two_is_reported_once() -> None:
    from finsl.model.spot import spot_segments

    class Cuts:
        def segments(
            self,
            clip: np.ndarray,
            begin: float | None,
            single: bool = False,
            min_signing: float = 0.5,
        ) -> list[tuple[int, int]]:
            # 0 and 1 touch, 2 follows a gap, 3 touches 2 but is another sign.
            return [(0, 10), (10, 20), (25, 35), (35, 45), (45, 55), (55, 65), (65, 75)]

    signs = {0: (0, 0.6), 10: (0, 0.9), 25: (0, 0.7), 35: (1, 0.8), 45: (1, 0.2), 55: (1, 0.8),
             65: (1, 0.7)}  # fmt: skip

    class Names:
        def classify(self, clip: np.ndarray, span: tuple[int, int], *_: object) -> np.ndarray:
            sign, p = signs[span[0]]
            probs = np.full(3, (1 - p) / 2)
            probs[sign] = p
            return probs

    clip = np.zeros((75, 99, 2), np.float32)
    found = spot_segments(Cuts(), Names(), clip, threshold=0.5)  # type: ignore[arg-type]
    # The two halves are one sign with the better half's probability; the same sign after
    # a gap, or after a cut that was not reported, is a new one.
    assert [(d.sign, d.first, d.last, d.prob) for d in found] == [
        (0, 0, 20, 0.9), (0, 25, 35, 0.7), (1, 35, 45, 0.8), (1, 55, 75, 0.8),
    ]  # fmt: skip
    assert (found[0].start, found[0].at) == (10, 20)


def test_an_answer_is_given_among_the_allowed_signs_only() -> None:
    # Four signs and an extra class with what is left of 1 (0.1).
    probs = np.array([0.5, 0.3, 0.06, 0.04])
    # All signs allowed: the first guess with its own probability.
    assert answer(probs, [0, 1, 2, 3], 0.3) == (0, pytest.approx(0.5))
    # The likeliest sign is not listened for: the best allowed one answers, with its
    # share among the allowed signs and the extra class (0.3 of 0.3 + 0.06 + 0.1).
    sign, confidence = answer(probs, [1, 2], 0.3) or (-1, 0.0)
    assert sign == 1 and confidence == pytest.approx(0.3 / 0.46)
    assert answer(probs, [1, 2], 0.7) is None  # below the threshold
    # The extra class is likelier than every allowed sign: unknown at any threshold.
    assert answer(probs, [2, 3], 0.0) is None
    # A cut the model gives wholly to the extra class.
    assert answer(np.zeros(4), [0, 1], 0.0) is None
    # A sign that is not listened for leads: an answer all the same, unless strict.
    assert answer(probs, [1, 2], 0.3, strict=True) is None
    assert answer(probs, [0, 2], 0.3, strict=True) == (0, pytest.approx(0.5 / 0.66))
    # With a lead the outside sign (0.5) must be that many times likelier than the best
    # allowed one (0.3): at 2 it is not, so the allowed sign answers as without strict.
    assert answer(probs, [1, 2], 0.3, strict=True, strict_lead=1.6) is None
    lenient = answer(probs, [1, 2], 0.3, strict=True, strict_lead=2)
    assert lenient == answer(probs, [1, 2], 0.3)
    assert answer(probs, [1, 2], 0.3, strict_lead=2) == lenient  # no effect without strict
    # "More than": an outside sign exactly that many times as likely is no refusal.
    even = np.array([0.5, 0.25, 0.2, 0.0])
    assert answer(even, [1, 2], 0.3, strict=True, strict_lead=2) == (1, pytest.approx(0.5))
    assert answer(even, [1, 2], 0.3, strict=True, strict_lead=1.99) is None
    for bad in (0.5, float("nan")):
        with pytest.raises(ValueError, match="strict_lead"):
            answer(probs, [1, 2], 0.3, strict=True, strict_lead=bad)
    # A cut without hands has no probabilities.
    assert answer(np.full(4, np.nan), [0, 1], 0.0) is None
    # A tie with the extra class is no answer.
    assert answer(np.array([0.5, 0.0]), [0], 0.0) is None
    with pytest.raises(ValueError):
        answer(probs, [], 0.3)
    with pytest.raises(ValueError):
        answer(probs, [1, 1], 0.3)


def test_the_variants_of_a_sign_answer_together() -> None:
    glosses = ["KATSOA(O_eteen)", "MIES", "KATSOA(O_taakse)", "MENNÄ", "MENNÄ-ULOS"]
    # A sign is numbered at the place of its first variant; another gloss is another sign,
    # and so is a gloss that shares its name with a sign of another meaning.
    assert sign_numbers(["PÄÄ(B)", "PÄÄ(G)", "HYVÄ(F)", "HYVÄ(B)", "OMA:"]) == [0, 1, 2, 2, 3]
    sign_of = sign_numbers(glosses)
    assert sign_of == [0, 1, 0, 2, 3]
    assert first_signs(sign_of, 2) == [0, 1, 2] and first_signs(sign_of, 4) == [0, 1, 2, 3, 4]
    # The model is sure of KATSOA and not of its variant; the extra class has 0.1.
    probs = np.array([0.25, 0.3, 0.3, 0.05, 0.0])
    everything = [0, 1, 2, 3, 4]
    assert by_sign(probs, everything, sign_of) == [
        (2, pytest.approx(0.55)), (1, 0.3), (3, 0.05), (4, 0.0),
    ]  # fmt: skip
    # Class by class MIES and a variant tie, and the first in the list answers; by sign
    # KATSOA does, as its likeliest variant, with what its variants have together.
    assert answer(probs, everything, 0.5) is None
    assert answer(probs, everything, 0.5, sign_of=sign_of) == (2, pytest.approx(0.55))
    # Strict: a sign that is not listened for leads with its variants together.
    assert answer(probs, [1], 0.3, strict=True) == (1, pytest.approx(0.75))
    assert answer(probs, [1], 0.3, strict=True, sign_of=sign_of) is None
    # The lead is counted on the sign too: KATSOA has 0.55 to MIES's 0.3, no variant twice
    # as much as MIES alone, and still under a lead of 2 only by its variants together.
    assert answer(probs, [1], 0.3, strict=True, sign_of=sign_of, strict_lead=1.8) is None
    assert answer(probs, [1], 0.3, strict=True, sign_of=sign_of, strict_lead=2) == (
        1,
        pytest.approx(0.75),
    )
    # A sign is allowed with all its variants or not at all.
    for some in ([0, 1], [2], [0, 3, 4]):
        with pytest.raises(ValueError, match="every variant"):
            answer(probs, some, 0.3, sign_of=sign_of)
    assert answer(probs, [0, 2], 0.3, strict=True, sign_of=sign_of) == (
        2,
        pytest.approx(0.55 / 0.65),
    )
    with pytest.raises(ValueError, match="every class"):
        answer(probs, everything, 0.3, sign_of=[0, 1])
