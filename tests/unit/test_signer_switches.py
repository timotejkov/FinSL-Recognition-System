"""Switches against signer memorisation (S1-S4): off by default, views and fingerprints unchanged."""
import math

import numpy as np
import torch

from finsl.model import features
from finsl.model.net import NetConfig, SignNet, hand_centric_inputs
from finsl.model.train import TrainConfig, _GradReverse, proportions


def _clip(t=20, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1, (t, features.N_POINTS, 2)).astype(np.float32)
    c[3:6, features.SLICES["left_hand"]] = np.nan
    c[::4, features.SLICES["lips"]] = np.nan
    return c


def test_defaults_off_and_dicts_unchanged():
    cfg = TrainConfig()
    assert cfg.proportions is False and cfg.adversary == 0.0
    assert "hand_size_median" not in NetConfig().to_dict() and "hand_centric" not in NetConfig().to_dict()


def test_proportions_keeps_missing_points_missing_and_changes_present_ones():
    c = _clip(); out = proportions(c, np.random.default_rng(1))
    assert out.shape == c.shape and out.dtype == np.float32
    assert np.array_equal(np.isnan(out), np.isnan(c))
    assert not np.allclose(out[np.isfinite(c)], c[np.isfinite(c)])


def test_proportions_leaves_shoulders_in_place():
    c = _clip(); out = proportions(c, np.random.default_rng(2)); p0 = features.SLICES["pose"].start
    for k in (features.L_SHOULDER, features.R_SHOULDER):
        assert np.array_equal(out[:, p0 + k], c[:, p0 + k])


def test_hand_size_median_equals_frame_size_for_a_rigid_hand():
    c = _clip(t=8)
    for part in ("right_hand", "left_hand"):
        sl = features.SLICES[part]; c[:, sl] = c[0, sl]  # same hand every frame
    x = torch.from_numpy(c)[None]
    a, b = hand_centric_inputs(x), hand_centric_inputs(x, median_size=True)
    assert torch.allclose(a, b, atol=1e-6)


def test_backbone_without_hand_inputs_loads_and_computes_the_same():
    torch.manual_seed(0)
    old = SignNet(5, NetConfig()); old.eval()
    new = SignNet(5, NetConfig(hand_centric=True, hand_size_median=True)); new.load_backbone(old.backbone_state())
    new.head.load_state_dict(old.head.state_dict()); new.eval()
    x = torch.from_numpy(np.nan_to_num(_clip(t=12), nan=0.0))[None]; m = torch.ones(1, 12, dtype=torch.bool)
    assert torch.allclose(old(x, m), new(x, m), atol=1e-5)


def test_gradient_reversal():
    x = torch.ones(3, requires_grad=True); _GradReverse.apply(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
