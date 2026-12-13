"""The shipped M1 training configurations parse and share one network definition."""

from pathlib import Path

import pytest

pytest.importorskip("torch")

from finsl.model.train import load_train_config

ROOT = Path(__file__).resolve().parents[2] / "configs"


def test_pretrain_and_cv_configs_share_the_network() -> None:
    pre = load_train_config(ROOT / "m1-pretrain.yaml")
    cv = load_train_config(ROOT / "m1-cv.yaml")
    assert pre.net == cv.net
