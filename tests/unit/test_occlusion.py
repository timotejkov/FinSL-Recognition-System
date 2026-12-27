"""Training views that lose the points a webcam loses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from finsl.errors import ConfigError
from finsl.model import features as F
from finsl.model import occlusion as O
from finsl.model import train as T
from finsl.model.store import Store
from finsl.model.tagger import TaggerConfig
from finsl.model.train import TrainConfig

RIGHT, LEFT, LIPS = F.SLICES["right_hand"], F.SLICES["left_hand"], F.SLICES["lips"]
POSE = F.SLICES["pose"].start


def view(frames: int = 40) -> np.ndarray:
    """A normalised view: shoulders at (-0.5, 0) and (0.5, 0), mouth above them, the right
    hand at chest height and the left hand low, at 1.2 under the shoulders."""
    clip = np.zeros((frames, F.N_POINTS, 2), np.float32)
    clip[:, POSE + F.R_SHOULDER] = (-0.5, 0.0)
    clip[:, POSE + F.L_SHOULDER] = (0.5, 0.0)
    clip[:, POSE + O.NOSE] = (0.0, -0.6)
    clip[:, LIPS] = (0.0, -0.45)
    clip[:, RIGHT] = (-0.3, 0.5)
    clip[:, LEFT] = (0.3, 1.2)
    return clip


def seen(clip: np.ndarray, part: slice) -> np.ndarray:
    return np.isfinite(clip[:, part, 0]).all(axis=1)


def test_nothing_changes_when_every_setting_is_zero() -> None:
    clip = view()
    O.occlude(clip, O.Occlusion(), np.random.default_rng(0), "left")
    assert np.array_equal(clip, view())
    assert not O.Occlusion() and O.Occlusion(one_hand=0.2)


def test_a_bottom_edge_takes_the_hand_below_it_and_nothing_else() -> None:
    clip = view()
    O.picture_edge(clip, np.zeros(2), 1.0, "bottom", 1.0)
    assert not seen(clip, LEFT).any()
    assert seen(clip, RIGHT).all() and seen(clip, LIPS).all()
    # Body points stay: MediaPipe guesses them outside the picture.
    assert np.isfinite(clip[:, F.SLICES["pose"]]).all()


def test_a_top_edge_under_the_nose_takes_the_mouth() -> None:
    clip = view()
    O.picture_edge(clip, np.zeros(2), 1.0, "top", 0.5)  # between mouth (0.45) and nose (0.6)
    assert not seen(clip, LIPS).any()
    assert seen(clip, RIGHT).all() and seen(clip, LEFT).all()
    high = view()
    O.picture_edge(high, np.zeros(2), 1.0, "top", 0.9)
    assert np.array_equal(high, view())


def test_edges_are_placed_from_the_shoulders_in_picture_coordinates_too() -> None:
    centre, width = np.array([0.8, 0.5], np.float32), 0.3
    clip = view() * width + centre
    O.picture_edge(clip, centre, width, "bottom", 1.0)
    assert not seen(clip, LEFT).any() and seen(clip, RIGHT).all()


def test_hands_are_lost_in_runs_at_about_the_asked_share() -> None:
    rng = np.random.default_rng(1)
    lost, runs = [], []
    for _ in range(300):
        clip = view(48)
        O.lose_hands_in_runs(clip, 0.2, rng)
        gone = ~seen(clip, RIGHT)
        lost.append(gone.mean())
        starts = int(gone[0]) + int((gone[1:] & ~gone[:-1]).sum())
        if starts:
            runs.append(gone.sum() / starts)
    assert 0.15 < np.mean(lost) < 0.25
    assert np.mean(runs) > 2.5  # runs, not single frames


def test_a_one_handed_view_has_no_weaker_hand_and_may_rest_its_arm() -> None:
    rng = np.random.default_rng(2)
    clip = view()
    O.one_handed(clip, "left", None, np.zeros(2), 1.0, rng)
    assert not seen(clip, LEFT).any() and seen(clip, RIGHT).all()
    assert np.array_equal(clip[:, POSE + F.L_WRIST], view()[:, POSE + F.L_WRIST])
    O.one_handed(clip, "left", O.REST_AT_SIDE, np.zeros(2), 1.0, rng)
    wrist = clip[:, POSE + F.L_WRIST]
    assert np.ptp(wrist, axis=0).max() == 0  # the arm does not move
    assert wrist[0, 0] > 0 and wrist[0, 1] > 1.5  # on the signer's left, well under the shoulders
    other = view()
    O.one_handed(other, "right", O.REST_AT_SIDE, np.zeros(2), 1.0, rng)
    assert other[0, POSE + F.R_WRIST, 0] < 0 and not seen(other, RIGHT).any()


def test_settings_are_checked() -> None:
    with pytest.raises(ConfigError):
        TrainConfig.from_dict({"one_hand": 1.0})
    with pytest.raises(ConfigError):
        TaggerConfig(hand_miss=-0.1)
    with pytest.raises(ConfigError):
        TaggerConfig(hand_miss=0.9)  # runs of four frames cannot lose that much
    assert TrainConfig.from_dict({"edge_cut": 0.2}).occlusion() == O.Occlusion(edge_cut=0.2)
    assert TaggerConfig(one_hand=0.3).to_dict()["one_hand"] == 0.3


def test_training_views_lose_points_only_when_asked(tmp_path: Path) -> None:

    frames = view(60).astype(np.float16)
    store = Store(
        tmp_path,
        {"source_kind": "dictionary", "fps": 25.0},
        [{"offset": 0, "length": 60, "span": [10, 50], "hands": "unknown"}],
        frames,
    )
    still = {"speed": [1, 1], "scale": [1, 1], "stretch": [1, 1], "rotate_deg": 0, "shift": 0,
             "frame_drop": 0, "hand_drop": 0, "boundary_jitter": 0}  # fmt: skip
    plain = T.TrainConfig.from_dict(still)
    one = T.TrainConfig.from_dict({**still, "one_hand": 0.99})
    a = T.train_view(store, 0, plain, np.random.default_rng(3))
    b = T.train_view(store, 0, one, np.random.default_rng(3))
    assert np.isfinite(a).all()
    weak = LEFT if np.isfinite(b[:, RIGHT]).all() else RIGHT
    assert not np.isfinite(b[:, weak]).any()
