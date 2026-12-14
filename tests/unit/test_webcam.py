import numpy as np

from finsl.model import features
from finsl.model.webcam import Conditions, degrade, draw

L_SH = features.SLICES["pose"].start + features.POSE_POINTS.index(features.L_SHOULDER)
R_SH = features.SLICES["pose"].start + features.POSE_POINTS.index(features.R_SHOULDER)


def clip(n=50):
    """Shoulders at y 0.5 (width 0.2), right hand moving at y 0.6, left hand resting at y 0.9."""
    p = np.zeros((n, features.N_POINTS, 2), np.float32)
    p[:, L_SH] = (0.6, 0.5)
    p[:, R_SH] = (0.4, 0.5)
    t = np.linspace(0, 1, n, dtype=np.float32)
    p[:, features.SLICES["right_hand"], 0] = 0.3 + 0.2 * t[:, None]
    p[:, features.SLICES["right_hand"], 1] = 0.6
    p[:, features.SLICES["left_hand"], 0] = 0.7
    p[:, features.SLICES["left_hand"], 1] = 0.9
    return p


def test_nothing_changes_without_conditions():
    p = clip()
    assert np.array_equal(degrade(p, Conditions(), np.random.default_rng(0)), p)


def test_edge_removes_only_the_hand_below_the_line():
    out = degrade(clip(), Conditions(edge=1.5), np.random.default_rng(0))  # line at y 0.8
    assert np.isnan(out[:, features.SLICES["left_hand"]]).all()
    assert np.isfinite(out[:, features.SLICES["right_hand"]]).all()
    keep = degrade(clip(), Conditions(edge=2.5), np.random.default_rng(0))  # line at y 1.0
    assert np.isfinite(keep).all()


def test_lost_hands_are_contiguous_runs_of_the_right_hand():
    out = degrade(clip(), Conditions(lose_other=0.5), np.random.default_rng(1))
    gone = np.isnan(out[:, features.SLICES["left_hand"]]).all(axis=(1, 2))
    assert gone.sum() == 25 and np.all(np.diff(np.flatnonzero(gone)) == 1)
    assert np.isfinite(out[:, features.SLICES["right_hand"]]).all()


def test_dominant_is_the_moving_hand_also_when_it_is_the_left():
    p = features.mirror(clip())  # mirroring swaps the hand slots
    out = degrade(p, Conditions(lose_other=1.0), np.random.default_rng(0))
    assert np.isnan(out[:, features.SLICES["right_hand"]]).all()
    assert np.isfinite(out[:, features.SLICES["left_hand"]]).all()


def test_slow_camera_repeats_frames_and_keeps_the_length():
    p = clip(50)
    out = degrade(p, Conditions(fps=12.5), np.random.default_rng(0))
    assert len(out) == 50
    assert np.array_equal(out[1], out[0]) and np.array_equal(out[2], p[2])


def test_noise_scales_with_the_shoulder_width():
    out = degrade(clip(200), Conditions(noise=0.01), np.random.default_rng(0))
    sd = np.nanstd(out[:, features.SLICES["left_hand"], 0] - 0.7)
    assert 0.0015 < sd < 0.0025  # 0.01 shoulder widths of 0.2


def test_draw_stays_in_the_training_ranges():
    rng = np.random.default_rng(0)
    for _ in range(100):
        c = draw(rng)
        assert 1.0 <= c.edge <= 2.0 and 0.3 <= c.lose_other <= 1.0 and 0.0 <= c.lose_dominant <= 0.25
        assert 12.0 <= c.fps <= 20.0 and 0.005 <= c.noise <= 0.02


def test_no_shoulders_leaves_the_clip_alone():
    p = clip()
    p[:, [L_SH, R_SH]] = np.nan
    out = degrade(p, draw(np.random.default_rng(0)), np.random.default_rng(0))
    assert np.array_equal(np.isnan(out), np.isnan(p))


def test_hand_centric_inputs_are_wrist_relative_and_scale_free():
    import torch

    from finsl.model.net import HAND_CENTRIC_FEATURES, NetConfig, SignNet, hand_centric_inputs

    p = clip(10)
    hs = features.SLICES["right_hand"]
    p[:, hs.start + 9] = p[:, hs.start] + np.array([0.0, -0.05], np.float32)  # knuckle 0.05 above the wrist
    p[:, hs.start + 4] = p[:, hs.start] + np.array([0.05, 0.0], np.float32)
    p[:, features.SLICES["left_hand"]] = np.nan
    x = torch.from_numpy(p)[None]
    f = hand_centric_inputs(x)
    assert f.shape == (1, 10, HAND_CENTRIC_FEATURES)
    right = f[0, :, : features.N_HAND * 2].reshape(10, features.N_HAND, 2)
    assert torch.allclose(right[:, 9], torch.tensor([0.0, -1.0]))
    assert torch.allclose(right[:, 4], torch.tensor([1.0, 0.0]))
    assert torch.all(f[0, :, features.N_HAND * 2 :] == 0)  # missing left hand -> zeros
    big = hand_centric_inputs(torch.from_numpy(p * 2)[None])
    assert torch.allclose(big, f, atol=1e-5)
    net = SignNet(5, NetConfig(dim=16, heads=2, blocks=1, hand_centric=True))
    out = net(x, torch.ones(1, 10, dtype=torch.bool))
    assert out.shape == (1, 5) and torch.isfinite(out).all()


def test_net_settings_without_hand_centric_keep_the_old_form():
    from finsl.model.net import NetConfig

    assert "hand_centric" not in NetConfig().to_dict()
    assert NetConfig(hand_centric=True).to_dict()["hand_centric"] is True
