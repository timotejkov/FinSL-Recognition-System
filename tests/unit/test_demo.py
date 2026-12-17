"""Live recognition without a camera: segmentation, the saved model and the overlay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from finsl.demo import save_sign
from finsl.errors import ConfigError, DataFormatError
from finsl.model import features
from finsl.model.segment import Segmenter
from finsl.stream import Recogniser, describe, frame_points
from finsl.ui import draw_text

from .test_model import _cv_store, _face, _signer_frames

CAMERA_FPS = 30.0
REST = {"right": (0.38, 0.78), "left": (0.62, 0.78)}


def _lower(parts: dict[str, np.ndarray], side: str) -> None:
    """Put one hand of the synthetic signer at the hip."""
    wrist = {"right": 16, "left": 15}[side]
    parts["pose"][:, wrist, :2] = REST[side]
    parts[f"{side}_hand"][:, :, :2] = np.array(REST[side]) + np.linspace(0, 0.03, 21)[:, None]


def _stream(
    signs: list[int], left_dominant: bool = False, sign_frames: int = 30, rest_frames: int = 15
) -> list[tuple[int, np.ndarray]]:
    """A camera stream: rest, then each sign followed by rest, as (t_ms, frame points)."""
    rng = np.random.default_rng(1)
    chunks = []
    for cls in [None, *signs]:
        if cls is not None:
            chunks.append(_signer_frames(sign_frames, cls, rng, left_dominant))
        rest = _signer_frames(rest_frames, 0, rng)
        _lower(rest, "right")
        _lower(rest, "left")
        chunks.append(rest)
    out = []
    for parts in chunks:
        parts["face"] = _face(len(parts["pose"]), 1.0)
        for i in range(len(parts["pose"])):
            frame = {k: v[i] for k, v in parts.items()}
            out.append((int(len(out) * 1000 / CAMERA_FPS), frame_points(frame, aspect=1.0)))
    return out


def test_frame_points_match_the_stored_features() -> None:
    parts = _signer_frames(4, 1, np.random.default_rng(0))
    parts["face"] = _face(4, 1.0)
    raw = features.RawFrames(np.arange(4) * 40, parts["pose"], parts["face"], parts["left_hand"],
                      parts["right_hand"])  # fmt: skip
    stored = features.featurise(raw, fps=25.0, aspect=1.5)
    assert stored is not None
    live = np.stack([frame_points({k: v[i] for k, v in parts.items()}, 1.5) for i in range(4)])
    np.testing.assert_array_equal(live, stored)


def _segments(seg: Segmenter, stream: list[tuple[int, np.ndarray]]) -> list:
    return [s for t, p in stream if (s := seg.feed(t, p)) is not None]


def test_a_sign_is_cut_when_the_hands_are_back_at_rest() -> None:
    seg, found = Segmenter(aspect=1.0), []
    stream = _stream([0, 1])
    for t, p in stream:
        s = seg.feed(t, p)
        if s is not None:
            found.append((s, t))
    assert len(found) == 2
    first, cut_at = found[0]
    # Frames 15-44 hold the first sign. The drop back to rest is fast movement, so the sign
    # ends up to 100 ms (the speed window) after the last frame away from rest.
    assert first.start_ms == stream[15][0]
    assert stream[44][0] <= first.end_ms <= stream[44][0] + 100
    assert cut_at - first.end_ms >= seg.gap_ms
    # Context on both sides, and nothing of the next sign.
    assert first.start_ms - seg.context_ms <= first.t_ms[0] < first.start_ms
    assert first.end_ms < first.t_ms[-1] <= first.end_ms + seg.context_ms
    assert len(first.points) == len(first.t_ms)


def test_a_hold_away_from_rest_does_not_end_the_sign() -> None:
    stream = _stream([0], sign_frames=20)
    held = [stream[34]] * 45  # the hand stays where the sign ended for 1.5 s
    stream = stream[:35] + held + stream[35:]
    stream = [(int(i * 1000 / CAMERA_FPS), p) for i, (_, p) in enumerate(stream)]
    found = _segments(Segmenter(aspect=1.0), stream)
    assert len(found) == 1
    assert found[0].start_ms == stream[15][0] and found[0].end_ms >= stream[79][0]


def test_a_small_fast_movement_near_rest_is_a_sign() -> None:
    stream = _stream([], rest_frames=60)
    wrist = features.SLICES["pose"].start + features.R_WRIST
    for i in range(20, 40):  # tapping: 0.15 shoulder widths, within the rest radius
        stream[i][1][wrist, 1] -= 0.03 * (i % 4 < 2)
    found = _segments(Segmenter(aspect=1.0), stream)
    assert len(found) == 1 and found[0].start_ms <= stream[23][0]


def test_a_hand_coming_into_the_picture_starts_a_sign() -> None:
    stream = [(t + 10_000, p) for t, p in _stream([1])]  # long after the last movement
    wrists = [features.SLICES["pose"].start + w for w in (features.L_WRIST, features.R_WRIST)]
    for i, (_, p) in enumerate(stream):
        if not 15 <= i < 45:
            p[wrists, 1] = 1.2  # below the picture, where a webcam does not see the hands
    found = _segments(Segmenter(aspect=1.0), stream)
    assert len(found) == 1
    assert (found[0].start_ms, found[0].end_ms) == (stream[15][0], stream[44][0])


def test_twitches_are_dropped_and_parked_hands_become_the_new_rest() -> None:
    seg = Segmenter(aspect=1.0)
    assert all(seg.feed(t, p) is None for t, p in _stream([0], sign_frames=8))
    # Hands parked away from rest for 3 s, back to the old rest for 3 s, then a sign.
    seg = Segmenter(aspect=1.0)
    parked = _stream([0], sign_frames=1)[15][1]
    stream = _stream([])[:15] + [(0, parked)] * 90 + _stream([], rest_frames=90) + _stream([1])
    stream = [(i * 33, p) for i, (_, p) in enumerate(stream)]
    found = []
    for t, p in stream:
        s = seg.feed(t, p)
        assert len(seg._frames) < 100  # frames of parked hands are not hoarded
        if s is not None:
            found.append(s)
    # Parking and coming back are no signs; the sign after them is found.
    assert len(found) == 1 and found[0].start_ms == stream[15 + 90 + 90 + 15][0]


def _long_movement() -> list[tuple[int, np.ndarray]]:
    """Rest, 3 s of fast movement without a pause, rest."""
    one = _stream([0])
    stream = one[:15] + one[15:45] * 3 + one[45:]
    return [(int(i * 1000 / CAMERA_FPS), p) for i, (_, p) in enumerate(stream)]


def test_ignored_movements_say_why() -> None:
    seg = Segmenter(aspect=1.0)
    _segments(seg, _stream([0], sign_frames=8))
    assert seg.ignored == "movement shorter than 0.5 s"
    _segments(seg, _stream([1]))
    assert seg.ignored == ""  # a real sign clears it
    seg = Segmenter(aspect=1.0, max_ms=2000)
    assert _segments(seg, _long_movement()) == []
    assert seg.ignored == "movement longer than 2 s"
    seg = Segmenter(aspect=1.0)
    parked = _stream([0], sign_frames=1)[15][1]
    stream = _stream([])[:15] + [(0, parked)] * 90
    _segments(seg, [(i * 33, p) for i, (_, p) in enumerate(stream)])
    assert seg.ignored.startswith("hands were still for 2 s")


def test_framing_problems_are_named() -> None:
    from finsl.stream import framing_problem

    ok = _stream([0])[20][1]
    assert framing_problem(ok) is None
    pose = features.SLICES["pose"].start
    gone = ok.copy()
    gone[pose + features.L_SHOULDER] = np.nan
    assert "nobody" in (framing_problem(gone) or "")
    headless = ok.copy()
    headless[pose, 1] = -0.1
    assert "head" in (framing_problem(headless) or "")
    close = ok.copy()  # shoulders twice as wide: the chest space ends below the picture
    close[:, 0] = (close[:, 0] - 0.5) * 3.5 + 0.5
    assert "too close" in (framing_problem(close) or "")


def _resting() -> np.ndarray:
    """A frame with head, shoulders and both wrists in a 16:9 picture."""
    points = _stream([0])[20][1].copy()
    pose = features.SLICES["pose"].start
    points[pose + features.L_WRIST] = points[pose + features.L_SHOULDER] + [0.0, 0.3]
    points[pose + features.R_WRIST] = points[pose + features.R_SHOULDER] + [0.0, 0.3]
    return points


def test_resting_hands_out_of_the_picture_are_a_framing_problem() -> None:
    from finsl.demo import rest_problem

    pose = features.SLICES["pose"].start
    ok = _resting()
    assert rest_problem(ok, 16 / 9) is None
    low = ok.copy()
    low[pose + features.R_WRIST, 1] = 0.97
    assert "below" in (rest_problem(low, 16 / 9) or "")
    beside = ok.copy()
    beside[pose + features.L_WRIST, 0] = 16 / 9 + 0.01
    assert "beside" in (rest_problem(beside, 16 / 9) or "")
    lost = ok.copy()
    lost[pose + features.L_WRIST] = np.nan
    assert "not found" in (rest_problem(lost, 16 / 9) or "")
    headless = ok.copy()
    headless[pose, 1] = -0.1
    assert "head" in (rest_problem(headless, 16 / 9) or "")


def test_the_framing_check_passes_after_two_unbroken_seconds_and_stays_passed() -> None:
    from finsl.demo import FRAMING_HELD_MS, FramingCheck

    pose = features.SLICES["pose"].start
    ok, low = _resting(), _resting()
    low[pose + features.R_WRIST, 1] = 1.2
    check = FramingCheck()
    assert not check.passed and check.problem
    for t in range(0, FRAMING_HELD_MS, 40):
        check.feed(t, ok, 16 / 9)
    assert not check.passed and check.problem is None
    check.feed(FRAMING_HELD_MS - 40, low, 16 / 9)  # a break: the two seconds start again
    assert "below" in (check.problem or "")
    for t in range(FRAMING_HELD_MS, 2 * FRAMING_HELD_MS, 40):
        check.feed(t, ok, 16 / 9)
    assert not check.passed
    check.feed(2 * FRAMING_HELD_MS, ok, 16 / 9)
    assert check.passed and check.measured is not None and check.measured["passed"]
    width = float(np.linalg.norm(ok[pose + features.L_SHOULDER] - ok[pose + features.R_SHOULDER]))
    assert check.measured["shoulder_width"] == round(width, 3)
    assert len(check.measured["wrists_y"]) == 2
    check.feed(2 * FRAMING_HELD_MS + 40, low, 16 / 9)  # the signer reaches for the key
    assert check.passed and "space" in check.lines()[-1][0]


def test_an_overridden_framing_check_says_so_in_what_it_measured() -> None:
    from finsl.demo import FramingCheck

    low = _resting()
    low[features.SLICES["pose"].start + features.R_WRIST, 1] = 1.2
    check = FramingCheck()
    check.feed(0, low, 16 / 9)
    check.override()
    assert check.passed
    assert check.measured == {"passed": False, "problem": check.problem}
    assert "below" in check.measured["problem"]


def test_the_input_ending_closes_the_sign_in_progress() -> None:
    seg = Segmenter(aspect=1.0)
    for t, p in _stream([2])[:40]:
        assert seg.feed(t, p) is None
    assert seg.signing
    last = seg.end()
    assert last is not None and last.end_ms == 39 * 1000 // 30
    assert seg.end() is None and not seg.signing


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from finsl.model.train import TrainConfig, fit

    tmp = tmp_path_factory.mktemp("fit")
    _, _, store = _cv_store(tmp)
    cfg = TrainConfig.from_dict(
        {
            "epochs": 12,
            "batch_size": 16,
            "warmup_epochs": 1,
            "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32},
        }
    )
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    report = fit(store, vocab, {"signbank:101": "TIETÄÄ"}, cfg, tmp / "model")
    # Signer 4 signs left-handed, without an annotated hand: the motion rule mirrors them.
    assert report["train_clips"] == 90 and report["signs"] == 3
    with pytest.raises(ConfigError, match="one rate"):
        fit(store, vocab, {}, TrainConfig(lr_candidates=(1e-3, 3e-4)), tmp / "no")
    with pytest.raises(DataFormatError, match="no training clips"):
        fit(store, [*vocab, "signbank:999"], {}, cfg, tmp / "no")
    return tmp / "model" / "model.pt"


def _recognised(rec: Recogniser, stream: list[tuple[int, np.ndarray]]) -> list[str]:
    return [r[0][0] for t, p in stream if (r := rec.feed(t, p))]


def test_saved_model_recognises_signs_in_a_camera_stream(model_path: Path) -> None:
    from finsl.model.train import load_model

    model = load_model(model_path)
    # Glosses come from the audit; a sign without one shows its ID.
    assert model.glosses == ["signbank:100", "TIETÄÄ", "signbank:102"]
    assert model.min_window == 12 and model.fps == 25.0
    np.testing.assert_allclose(np.exp(model.log_prior), [1 / 3] * 3)
    rec = Recogniser(model, min_confidence=0.0, segmenter=Segmenter(aspect=1.0))
    assert _recognised(rec, _stream([1, 0, 2, 1])) == [
        "TIETÄÄ",
        "signbank:100",
        "signbank:102",
        "TIETÄÄ",
    ]


@pytest.mark.parametrize("hand", ["auto", "left"])
def test_left_handed_signing_is_recognised(model_path: Path, hand: str) -> None:
    from finsl.model.train import load_model

    rec = Recogniser(
        load_model(model_path), hand=hand, min_confidence=0.0, segmenter=Segmenter(aspect=1.0)
    )
    assert _recognised(rec, _stream([2, 0], left_dominant=True)) == [
        "signbank:102",
        "signbank:100",
    ]


def test_unsure_results_are_marked_and_segments_without_hands_dropped(model_path: Path) -> None:
    from finsl.model.train import load_model

    model = load_model(model_path)
    strict = Recogniser(model, min_confidence=1.0, segmenter=Segmenter(aspect=1.0))
    results = [r for t, p in _stream([1]) if (r := strict.feed(t, p)) is not None]
    assert len(results) == 1 and not strict.confident(results[0])
    assert Recogniser(model, min_confidence=0.0).confident(results[0])
    # Arms raised but no hand detected (out of frame, or not a person signing).
    stream = _stream([1])
    for _, p in stream:
        p[features.SLICES["right_hand"]] = p[features.SLICES["left_hand"]] = np.nan
    assert (
        _recognised(Recogniser(model, min_confidence=0.0, segmenter=Segmenter(aspect=1.0)), stream)
        == []
    )
    with pytest.raises(ConfigError):
        Recogniser(model, hand="both")


def test_prior_correction_divides_out_the_training_frequency(model_path: Path) -> None:
    from finsl.model.train import load_model

    model = load_model(model_path)
    model.log_prior = np.log(np.array([0.8, 0.1, 0.1]))
    stream = _stream([0])
    clip = np.stack([p for _, p in stream])
    plain = model.classify(clip, (15, 45), prior_correction=False)
    adjusted = model.classify(clip, (15, 45))
    assert plain is not None and adjusted is not None
    want = plain / np.exp(model.log_prior)
    np.testing.assert_allclose(adjusted, want / want.sum(), rtol=1e-6)
    assert model.classify(np.full_like(clip, np.nan), (15, 45)) is None


def test_other_files_are_not_loaded_as_models(tmp_path: Path, model_path: Path) -> None:
    import torch

    from finsl.errors import InputMissingError
    from finsl.model.train import load_model

    with pytest.raises(InputMissingError):
        load_model(tmp_path / "none.pt")
    torch.save({"schema": "finsl.backbone/1"}, tmp_path / "backbone.pt")
    with pytest.raises(DataFormatError, match="finsl model fit"):
        load_model(tmp_path / "backbone.pt")
    doc = torch.load(model_path, weights_only=True)
    doc["layout"] = {**doc["layout"], "version": 2}
    torch.save(doc, tmp_path / "old.pt")
    with pytest.raises(DataFormatError, match="layout"):
        load_model(tmp_path / "old.pt")


def test_overlay_draws_finnish_glosses_and_the_status_line() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    out = draw_text(frame, [("TIETÄÄ", 0.91), ("ÄITI", 0.05), ("YÖ", 0.02)])
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert out[:48].max() > 200 and not out[60:].any()  # text in the band at the top only
    assert not frame.any()  # the camera frame itself is left alone
    out = draw_text(frame, None, "last sign: ÄITI 30%")
    assert out[-15:].max() > 150 and not out[:200].any()  # only the line at the bottom
    # A line longer than the picture is wide is set smaller: its end is still drawn, and
    # the right margin stays free.
    # (Small type is faint, so drawn means any ink at all on the black picture.)
    wide = np.zeros((240, 640, 3), np.uint8)
    out = draw_text(wide, None, "ready   |   right-handed   |   last sign: " + "ÄITI 30%  " * 12)
    assert out[-15:, 400:632].any() and not out[-15:, 636:].any()


def test_every_cut_sign_is_described() -> None:
    assert describe([("KOIRA", 0.91), ("VESI", 0.05)], True) == "last sign: KOIRA 91%  VESI 5%"
    assert describe([("KOIRA", 0.31)], False).endswith("(too unsure to show)")
    assert "no hand detected" in describe([], False)


@pytest.mark.parametrize(
    "args",
    [
        ["demo"],
        ["demo", "--model", "m.pt", "--hand", "both"],
        ["demo", "--model", "m.pt", "--min-confidence", "1.5"],
        ["demo", "--model", "m.pt", "--camera", "0", "--video", "v.mp4"],
        ["model", "fit", "--store", "s", "--audit", "a", "--out", "o", "--lr", "0"],
    ],
)
def test_cli_refuses_bad_arguments(args: list[str]) -> None:
    from finsl.cli import main

    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2


def test_demo_cli_reports_a_missing_model(tmp_path: Path) -> None:
    from finsl.cli import main

    assert main(["demo", "--model", str(tmp_path / "model.pt")]) == 3


def test_a_live_segment_gets_the_view_of_a_stored_test_clip(tmp_path: Path) -> None:
    from finsl.model.train import eval_view, live_view

    _, _, store = _cv_store(tmp_path)
    for i in (0, len(store.items) - 1):  # the last signer is left-handed
        item = store.items[i]
        live = live_view(store.clip(i), tuple(item["span"]), None, max_len=16, min_window=12)
        assert live is not None
        np.testing.assert_array_equal(live, eval_view(store, i, max_len=16, min_window=12))


def test_a_logged_sign_can_be_classified_again(tmp_path: Path, model_path: Path) -> None:
    import json

    from finsl.model.segment import Segment
    from finsl.model.train import load_model

    rec = Recogniser(load_model(model_path), segmenter=Segmenter(aspect=1.0))
    results = [r for t, p in _stream([2]) if (r := rec.feed(t, p)) is not None]
    assert rec.last_segment is not None
    save_sign(tmp_path / "log", 1, rec.last_segment, results[0], aspect=1.0)
    row = json.loads((tmp_path / "log" / "signs.jsonl").read_text(encoding="utf-8"))
    assert row["sign"] == 1 and row["result"][0][0] == results[0][0][0]
    z = np.load(tmp_path / "log" / "sign-001.npz")
    seg = Segment(z["t_ms"], z["points"], int(z["span_ms"][0]), int(z["span_ms"][1]))
    assert rec.classify(seg) == results[0]


def test_guide_finds_reference_videos_and_scores_answers(tmp_path: Path, model_path: Path) -> None:
    from finsl.demo import Guide, guide_items, guide_panel
    from finsl.errors import InputMissingError
    from finsl.model.train import load_model

    model = load_model(model_path)
    model.glosses = ["KOIRA", "TULLA(B)", "SAMA(L_alas)"]
    videos = tmp_path / "videos"
    for name in (
        "KO/KOIRA-100_vid7.mp4",
        "KO/KOIRA-100_vid3.mp4",
        "KO/KOIRA-100_vid71_x9Yz.mp4",
        "TU/TULLA%28B%29-101_vid1.mp4",
    ):
        (videos / name).parent.mkdir(parents=True, exist_ok=True)
        (videos / name).touch()
    items = guide_items(model, ["TULLA", "KOIRA"], videos, rounds=2)
    assert [g for g, _ in items] == ["TULLA(B)", "KOIRA", "TULLA(B)", "KOIRA"]
    assert items[1][1].name == "KOIRA-100_vid3.mp4"
    with pytest.raises(ConfigError, match="not a sign of this model"):
        guide_items(model, ["KISSA"], videos)
    with pytest.raises(InputMissingError, match="no reference video"):
        guide_items(model, ["SAMA"], videos)
    with pytest.raises(InputMissingError):
        guide_items(model, ["KOIRA"], tmp_path / "none")
    # An entry can hold videos of several forms: the one to show can be named.
    assert guide_items(model, ["KOIRA@vid7"], videos)[0][1].name == "KOIRA-100_vid7.mp4"
    assert guide_items(model, ["KOIRA@vid71"], videos)[0][1].name == "KOIRA-100_vid71_x9Yz.mp4"
    with pytest.raises(InputMissingError, match="no reference video vid9 for KOIRA"):
        guide_items(model, ["KOIRA@vid9"], videos)

    # A programme file names the signs by their ids and the videos by their file names.
    from finsl.demo import programme_items

    model.signs = ["s:1", "s:2", "s:3"]
    rows = [
        ("s:2", "TULLA(B)", "TULLA%28B%29-101_vid1.mp4"),
        ("s:1", "KOIRA", "KOIRA-100_vid7.mp4"),
    ]
    listed = programme_items(model, rows, videos)
    assert [(g, v.name) for g, v in listed] == [(g, v) for _, g, v in rows]
    # The sign id decides: a gloss written another way in the file is shown as the model's.
    other = programme_items(model, [("s:1", "KOIRA_testi", "KOIRA-100_vid7.mp4")], videos)
    assert other[0][0] == "KOIRA"
    with pytest.raises(ConfigError, match="not a sign of this model"):
        programme_items(model, [("s:9", "KOIRA", "KOIRA-100_vid7.mp4")], videos)
    with pytest.raises(InputMissingError, match="is not in"):
        programme_items(model, [("s:1", "KOIRA", "KOIRA-100_vid9.mp4")], videos)

    # The sign counts, whichever of its variants the model took it for.
    assert Guide(items[:1]).record([("TULLA(G)", 0.9)])["top1"]
    guide = Guide(items[:2])
    assert guide.current == items[0]
    assert guide.record([("TULLA(B)", 0.9), ("KOIRA", 0.05)])["top1"]
    wrong = guide.record([("TULLA(B)", 0.6), ("SAMA(L_alas)", 0.2), ("KOIRA", 0.1)])
    assert not wrong["top1"] and wrong["top3"] and wrong["n"] == 2
    assert guide.current is None and guide.summary() == "1 of 2 right, 2 of 2 in the top 3"
    with pytest.raises(ValueError):
        guide.record([("KOIRA", 1.0)])
    guide.undo()  # the second answer was a stray movement
    assert guide.current == items[1] and guide.summary() == "1 of 1 right, 1 of 1 in the top 3"
    missed = guide.skip()  # made, and not recognised
    assert missed["expected"] == "KOIRA" and not missed["top1"] and not missed["top3"]
    assert guide.current is None and guide.summary() == "1 of 2 right, 1 of 2 in the top 3"
    guide.undo()
    assert guide.unknown()["unknown"]  # a sign the signer does not know is no miss
    assert guide.current is None and guide.summary() == "1 of 1 right, 1 of 1 in the top 3"

    reference = np.full((72, 128, 3), 200, np.uint8)
    panel = guide_panel(360, reference, [("sign 1 of 2", 15), ("ÄITI", 40)])
    assert panel.shape == (360, 320, 3)
    assert panel[:100].max() > 200 and (panel[-100:] == 200).all()  # text above the video


def test_guide_needs_the_reference_videos(tmp_path: Path, model_path: Path) -> None:
    from finsl.cli import main

    assert main(["demo", "--model", str(model_path), "--guide", "KOIRA"]) == 2


def test_min_signing_needs_a_tagger(model_path: Path) -> None:
    from finsl.cli import main

    assert main(["demo", "--model", str(model_path), "--min-signing", "0.3"]) == 2
    with pytest.raises(SystemExit):  # the parser refuses a line that no frame can pass
        main(["demo", "--model", str(model_path), "--min-signing", "1"])


def test_a_test_recording_needs_a_guide_for_single_signs(tmp_path: Path, model_path: Path) -> None:
    from finsl.cli import main

    videos = tmp_path / "videos"
    videos.mkdir()
    for more in ([], ["--signer", "S01"]):
        args = ["demo", "--model", str(model_path), "--videos", str(videos), "--record", "r"]
        assert main([*args, *more]) == 2
    assert not Path("r").exists()


def test_trace_rows_record_what_the_segmenter_saw() -> None:
    import json

    from finsl.stream import trace_row

    seg = Segmenter(aspect=1.0)
    rows = []
    for t, p in _stream([0])[:25]:
        seg.feed(t, p)
        rows.append(json.loads(json.dumps(trace_row(t, p, seg, None))))
    assert not rows[5]["signing"] and rows[20]["signing"]
    assert rows[5]["wrists"][1] == rows[5]["rest"][1] == [0.38, 0.78]  # right wrist at rest
    assert rows[20]["rest"] == rows[14]["rest"]  # frozen during the sign
    assert rows[20]["hands"] == [True, True] and rows[20]["problem"] is None


def test_the_tagger_recogniser_reports_a_sign_cut_in_two_once() -> None:
    from collections import deque
    from types import SimpleNamespace

    from finsl.stream import TagRecogniser

    # What the classifier says of the cut that starts at each frame: (sign, probability).
    says = {0: (0, 0.6), 10: (0, 0.9), 20: (0, 0.8), 35: (0, 0.7), 45: (0, 0.2), 55: (0, 0.8)}

    def classify(clip: np.ndarray, span: tuple[int, int], *_: object) -> np.ndarray:
        sign, p = says[int(clip[span[0], 0, 0])]
        probs = np.full(3, (1 - p) / 2)
        probs[sign] = p
        return probs

    model = SimpleNamespace(fps=25.0, glosses=["A", "B", "C"], classify=classify)
    tagger = SimpleNamespace(fps=25.0, reference_frames=75, cutting=lambda single: (0.2, 1))
    live = TagRecogniser(model, tagger, context=0)  # type: ignore[arg-type]
    live._clip = deque(np.full((99, 2), float(k), np.float32) for k in range(70))

    def reported(cut: tuple[int, int]) -> str | None:
        result = live._classify(cut)
        return None if result is None else f"{result[0][0]} {result[0][1]:.1f}"

    # Three cuts that touch are one sign, reported when its first part ends (so with that
    # part's probability, where spot_segments gives the best part's).
    live._row = {"t": 0}
    assert [reported(c) for c in [(0, 10), (10, 20), (20, 30)]] == ["A 0.6", None, None]
    # The frames kept for the log are those of the reported part, and the trace row of the
    # frame names what was left out.
    assert live.last_segment is not None and len(live.last_segment.points) == 10
    assert live.last_segment.points[0, 0, 0] == 0
    assert live.trace(0, live._clip[0], None) == {"t": 0, "repeat": "A", "problem": None}
    # For the guide, the three parts can be named as one stretch; nothing else changes.
    assert live.last_cut == (0, 10)
    whole = live.name(0, 30)
    assert whole is not None and whole[0] == ("A", 0.6) and live.last_cut == (0, 10)
    # After a gap it is a new sign, and so it is after a cut the classifier was unsure of.
    assert [reported(c) for c in [(35, 45), (45, 55), (55, 65)]] == ["A 0.7", "B 0.4", "A 0.8"]
    # A test recording counts every cut, the repeats too, each with its first and last ms.
    cuts = live.take_cuts()
    assert [c[:2] for c in cuts[:3]] == [(0, 360), (400, 760), (800, 1160)]
    assert all(c[2] is not None and c[2].shape == (3,) for c in cuts)
    assert [int(np.argmax(c[2])) for c in cuts if c[2] is not None] == [0, 0, 0, 0, 1, 0]
    assert live.take_cuts() == []
    live._clip = deque(np.full((99, 2), np.nan, np.float32) for _ in range(70))
    assert live._classify((0, 10)) is None  # no hand in the cut: written down all the same
    assert live.take_cuts() == [(0, 360, None)]


def test_the_view_is_drawn_as_large_as_the_window_allows() -> None:
    from finsl.ui import PANEL_WIDTH, fitted, view_height

    guided = 16 / 9 + PANEL_WIDTH
    # A wide view fills the width of a full laptop screen, not 567 lines of it.
    assert view_height((2380, 1547), guided) == int(2380 / guided) == 892
    assert view_height((2380, 1547), 16 / 9) == 1338  # without the panel
    assert view_height((4000, 3000), 16 / 9) == 1440  # no larger than is of use
    assert view_height((300, 200), 16 / 9) == 240 and view_height((0, 0), 16 / 9) == 720
    # The view keeps its proportions in a window of other proportions: black around it.
    view = np.full((90, 240, 3), 255, np.uint8)
    full = fitted(view, (1000, 750))
    assert full.shape == (180, 240, 3) and (full[45:135] == 255).all() and not full[:45].any()
    assert fitted(view, (1000, 100)).shape == (90, 900, 3)
    assert fitted(view, (0, 0)) is view


def test_the_guided_view_fills_a_screen_and_keeps_long_sign_names_whole() -> None:
    from functools import partial

    from finsl.demo import guide_lines, guided_view, stacked
    from finsl.ui import fitted, guide_text, view_height

    window = (2380, 1547)  # a laptop screen: the reference video goes below the picture
    assert stacked(window) and not stacked((3000, 1000)) and not stacked((0, 0))
    tall = view_height((window[0] * 2 // 3, window[1] // 2), 16 / 9)
    picture = np.full((tall, round(tall * 16 / 9), 3), 90, np.uint8)
    reference = np.full((360, 640, 3), 200, np.uint8)
    lines = partial(guide_lines, ("sign 2 of 50", "KATSOA(O_eteen)"), "1. LUMI: recorded", True)
    view = guided_view(picture, reference, lines, window)
    assert view.shape[0] == 2 * tall and abs(view.shape[1] / view.shape[0] - 2380 / 1547) < 0.01
    assert fitted(view, window).shape[0] == view.shape[0]  # nothing left black around it
    w = picture.shape[1]
    assert (view[:tall, :w] == 90).all() and (view[tall:, :w] == 200).all()
    text = view[:, w:]
    assert text.max() > 200 and not text[:, -8:].any()  # the sign name ends before the edge
    # The video is as large as the picture, and the sign name far larger than key hints.
    name, hint = lines(2 * tall)[1][1], lines(2 * tall)[-1][1]
    assert name >= 200 and name > 4 * hint and len(lines(100)) == 8
    # When a recording is through, the page says that the window closes by itself.
    done = guide_lines(("valmis, kiitos / finished, thank you", ""), "", True, 900, closing=True)
    assert [text for text, _ in done][1] == "ikkuna sulkeutuu / the window closes"
    # A window of unknown size or a very wide one: text and video in a panel at the side.
    side = guided_view(picture, reference, lines, (0, 0))
    assert side.shape[0] == tall and side.shape[1] > w
    # A line that is too long is set smaller, not cut off.
    narrow = guide_text(200, 150, [("NIIN-JUURI_ja_paljon_muuta", 60)])
    assert narrow.max() > 150 and not narrow[:, -4:].any()


def test_the_consent_page_shows_the_signers_code_and_every_line() -> None:
    from finsl.testset import CONSENT
    from finsl.ui import consent_page

    page = consent_page("S01")
    assert page.shape == (760, 1280, 3) and page.max() > 200
    assert not page[:, -24:].any() and not page[-24:].any()  # no line runs off the page
    assert page[-70:-24].any()  # the keys are the last lines, and they are on it
    # The code is what a signer gives to have the recording deleted: it is on the page.
    assert (consent_page("S02") != page).any()
    assert any("withdraw" in line for line in CONSENT) and any("code" in line for line in CONSENT)


def test_signs_outside_the_model_are_prompted_and_kept_apart(
    tmp_path: Path, model_path: Path
) -> None:
    from finsl.demo import Guide, outside_items
    from finsl.errors import InputMissingError
    from finsl.model.train import load_model

    model = load_model(model_path)
    model.glosses = ["KOIRA", "TULLA(B)", "SAMA(L_alas)"]
    model.signs = ["s:1", "s:2", "s:3"]
    videos = tmp_path / "videos"
    for name in ("KO/KOIRA-100_vid7.mp4", "KY/KYN%C3%84-1245_vid2246.mp4"):
        (videos / name).parent.mkdir(parents=True, exist_ok=True)
        (videos / name).touch()
    items, ids = outside_items(model, [("s:9", "KYNÄ", "KYN%C3%84-1245_vid2246.mp4")], videos)
    assert [(g, v.name) for g, v in items] == [("KYNÄ", "KYN%C3%84-1245_vid2246.mp4")]
    assert ids == {"KYNÄ": "s:9"}
    # A sign of the model is no sign outside it, under its id or its gloss.
    with pytest.raises(ConfigError, match="is a sign of this model"):
        outside_items(model, [("s:1", "KOIRA_x", "KOIRA-100_vid7.mp4")], videos)
    with pytest.raises(ConfigError, match="is a sign of this model"):
        outside_items(model, [("s:8", "KOIRA", "KOIRA-100_vid7.mp4")], videos)
    # Nor is a variant of one: the guide would take an answer of the model's sign as right.
    with pytest.raises(ConfigError, match="is a sign of this model"):
        outside_items(model, [("s:8", "SAMA(R_ylos)", "KOIRA-100_vid7.mp4")], videos)
    with pytest.raises(InputMissingError, match="is not in"):
        outside_items(model, [("s:9", "KYNÄ", "KYN%C3%84-1245_vid1.mp4")], videos)
    with pytest.raises(ConfigError, match="listed twice"):
        twice = [("s:9", "KYNÄ", "KYN%C3%84-1245_vid2246.mp4")] * 2
        outside_items(model, [twice[0], ("s:10", *twice[1][1:])], videos)

    koira = (model.glosses[0], videos / "KO/KOIRA-100_vid7.mp4")
    guide = Guide([koira, *items], outside=ids)
    assert guide.sign_id(model, "KOIRA") == "s:1" and guide.sign_id(model, "KYNÄ") == "s:9"
    assert guide.record([("KOIRA", 0.9)])["top1"]
    said = guide.record([("KOIRA", 0.6)])  # an answer for a sign the model does not know
    assert said["outside"] and not said["top1"]
    assert guide.summary() == (
        "1 of 1 right, 1 of 1 in the top 3; 1 of 1 signs outside the model named"
    )


def test_signs_outside_the_model_go_with_a_guided_test(model_path: Path, tmp_path: Path) -> None:
    from finsl.cli import main

    listed = tmp_path / "outside.tsv"
    listed.write_text("sign_id\tgloss\tvideo\ns:9\tKYNÄ\tk.mp4\n", encoding="utf-8")
    assert main(["demo", "--model", str(model_path), "--outside-file", str(listed)]) == 2
