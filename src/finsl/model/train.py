"""Training, pretraining and signer-independent cross-validation.

* :func:`pretrain` trains the network on a pretraining store (ASL) and saves its backbone.
* :func:`cross_validate`: for each of the 5 signer folds it trains on
  the other folds (plus dictionary clips, which are training-only) and tests on the held-out
  signers, once from random initialisation and once from the pretrained backbone, for each
  seed. No setting is chosen on a test fold: the schedule is fixed in the configuration.
* :func:`summarise` turns the saved per-run predictions into the ``finsl.cv-results/2``
  document: top-1 and top-5 against vocabulary size (the first N candidates of the token-count
  ranking, in steps of 10, each scored with the model's answers restricted to those N
  signs) and against tokens per sign, with and without pretraining.

Everything that decides a result (configuration, store, vocabulary and backbone hashes,
code and torch versions, device, seeds) is written next to it, so a run can be repeated from
a tagged commit; on a GPU, results agree up to floating-point non-determinism.
A saved run is reused only when all of these match, and is written so that an interrupted
job never leaves a half-written run behind.
"""

from __future__ import annotations

import itertools
import math
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .. import __version__
from ..errors import ConfigError, DataFormatError, InputMissingError
from ..io_utils import json_text, read_json, sha256_file, sha256_text, utc_now, write_json
from . import features, webcam
from .net import NetConfig, SignNet
from .segment import span_rule
from .store import Store

N_FOLDS = 5


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    # A token shorter than this many frames is widened with stored context, equally on both
    # sides, at training and test time alike (see token_window).
    min_window: int = 12
    # Augmentation (training only).
    boundary_jitter: float = 0.15  # share of the window the start and end may move by
    speed: tuple[float, float] = (0.8, 1.25)
    scale: tuple[float, float] = (0.9, 1.1)
    # x scaled against y: camera aspect, lens and the error of the GISLR aspect estimate.
    stretch: tuple[float, float] = (0.9, 1.1)
    rotate_deg: float = 10.0
    shift: float = 0.1
    frame_drop: float = 0.1
    hand_drop: float = 0.05
    # Share of the sign views degraded as by an ordinary webcam before the other variations
    # (see webcam.degrade and webcam.draw); 0: none.
    webcam: float = 0.0
    threads: int = 0  # 0: leave torch's default
    device: str = "auto"  # auto: CUDA, then Apple MPS, then CPU
    workers: int = 0  # processes preparing batches; 0: in the training process
    # Cross-validation: the signers of this many recording groups (see signer_group) are
    # taken out of the training folds as validation, and the weights of the epoch (checked
    # every val_every epochs) that gives the true signs of the validation tokens the highest
    # class-balanced log-probability are the ones tested. The test fold is never looked at.
    # 0: no validation; the last epoch is tested.
    val_groups: int = 0
    val_every: int = 5
    # Cross-validation: with values, every run of every arm trains once per learning rate and
    # keeps the one whose model scores best on the validation signers (needs val_groups), so
    # each arm gets its own rate from the same search. Empty: ``lr``.
    lr_candidates: tuple[float, ...] = ()
    # Learning rate of a loaded (pretrained) backbone as a share of the learning rate; the
    # new classifier always trains at the full rate.
    backbone_lr_scale: float = 1.0
    # A final fit (``fit``) with a share above 0 trains one more class, "no sign", on this
    # many examples per sign example (see background_examples), so that the model can be
    # slid over a stream and say where a sign is (``spot``).
    background: float = 0.0
    # With background: cut every training window as ``spot`` cuts the stream (SPOT_LENGTHS;
    # see stream_window and off_windows) instead of by the token rule, so that the model
    # is trained on what it is slid over.
    spot_windows: bool = False
    # With background: False leaves out the windows of rest and of parts of signs, so that
    # the extra class is "another sign" only: for a classifier that is given cut signs (by
    # the tagger) and has to turn away those outside its vocabulary, not to find signs.
    background_windows: bool = True
    # A final fit (``fit``): train on every clip in both orientations, as made and
    # mirrored, half of the time each. Recognition with such a model never mirrors, so it
    # needs no decision about the signer's dominant hand (which wrist motion gets wrong
    # for a third of signs, and a fixed right hand gets wrong for a left-handed signer).
    both_views: bool = False
    # How many times an epoch shows each dictionary clip of a sign in the vocabulary, each
    # time cut and augmented anew. Dictionary clips are the only signs made one at a time,
    # as at a camera, and a few per sign: among the corpus tokens of 209 signs they are
    # under 2% of the examples. A final fit (``fit``) only. The repeats are examples like
    # any other: they count as training clips of their sign in the prior correction, and
    # the "no sign" class (``background``, a share of the sign examples) grows with them.
    dictionary_repeat: int = 1
    # Body-proportion augmentation of sign views (training only; see proportions): hands
    # resized about their wrists, arms' reach rescaled about the shoulders, head moved and
    # resized, as bodies differ between signers. False: views as before, bit for bit.
    proportions: bool = False
    # Signer-adversarial training: the largest weight (reached by the end of training) of a
    # gradient-reversed signer classifier on the clip embedding of the corpus training
    # signers' items; 0: none.
    adversary: float = 0.0
    # A final fit (``fit``): hold out the signers of val_groups recording groups and keep
    # the epoch whose weights score best on them (as cross-validation does) instead of the
    # last. False: the last epoch, as before, whatever val_groups says.
    select_epoch: bool = False
    net: NetConfig = field(default_factory=NetConfig)

    def __post_init__(self) -> None:
        if any(not v > 0 for v in self.lr_candidates) or not self.lr > 0:
            raise ConfigError("learning rates must be positive")
        # Compared as printed, so that logs and run.json name each candidate unambiguously.
        if len({f"{v:g}" for v in self.lr_candidates}) != len(self.lr_candidates):
            raise ConfigError("lr_candidates has duplicates")
        if not self.backbone_lr_scale >= 0:
            raise ConfigError("backbone_lr_scale must be 0 or more")
        if not self.background >= 0:
            raise ConfigError("background must be 0 or more")
        if self.dictionary_repeat < 1:
            raise ConfigError("dictionary_repeat must be 1 or more")
        if self.spot_windows and not self.background:
            raise ConfigError("spot_windows needs the background setting above 0")
        if self.spot_windows and not self.background_windows:
            raise ConfigError("spot_windows is about the windows background_windows leaves out")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        d = dict(d)
        net = NetConfig(**d.pop("net", {}))
        known = set(cls.__dataclass_fields__) - {"net"}
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"unknown training settings: {sorted(unknown)}")
        for k in ("speed", "scale", "stretch"):
            if k in d:
                d[k] = tuple(d[k])
        if "lr_candidates" in d:
            v = d["lr_candidates"]
            d["lr_candidates"] = tuple(v) if isinstance(v, (list, tuple)) else (v,)
        return cls(net=net, **d)

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "net"}
        out["speed"], out["scale"] = list(self.speed), list(self.scale)
        out["stretch"] = list(self.stretch)
        out["lr_candidates"] = list(self.lr_candidates)
        out["net"] = self.net.to_dict()
        return out


# ------------------------------------------------------------------------- batching


def _fit_length(clip: np.ndarray, max_len: int) -> np.ndarray:
    """Clips longer than the model's window are subsampled evenly to ``max_len`` frames."""
    if len(clip) <= max_len:
        return clip
    idx = np.round(np.linspace(0, len(clip) - 1, max_len)).astype(np.int64)
    return clip[idx]


def _window(clip: np.ndarray, lo: int, hi: int, mirrored: bool | None) -> np.ndarray:
    """Normalised, right-dominant view of ``clip[lo:hi]`` from that window's frames only.
    ``mirrored`` is as for :func:`features.prepare`."""
    view = features.prepare(clip[lo:hi], mirrored=mirrored)
    if view is None:  # no frame of the window has both shoulders: use the whole clip's
        view = features.prepare(clip[lo:hi], features.shoulder_frame(clip), mirrored)
    if view is None:
        raise DataFormatError("clip without a shoulder reference in a feature store")
    return view


def token_window(span: tuple[int, int], length: int, min_window: int) -> tuple[int, int]:
    """Frames a model sees of a token: its span, widened equally on both sides to
    ``min_window`` frames where the clip has the context (a side that runs out gives the
    rest to the other). Test windows are exactly this; training jitters around it."""
    s0, s1 = span
    want = min(max(min_window, s1 - s0), length)
    lo = max(0, s0 - (want - (s1 - s0)) // 2)
    hi = min(length, lo + want)
    return max(0, hi - want), hi


def eval_view(store: Store, i: int, max_len: int, min_window: int) -> np.ndarray:
    """A clip as seen at test time: its token window."""
    clip = store.clip(i)
    lo, hi = token_window(store.items[i]["span"], len(clip), min_window)
    mirrored = features.mirror_for_hands(store.items[i].get("hands"))
    return _fit_length(_window(clip, lo, hi, mirrored), max_len)


def live_view(
    clip: np.ndarray, span: tuple[int, int], mirrored: bool | None, max_len: int, min_window: int
) -> np.ndarray | None:
    """A segment of live input as the model sees test clips (:func:`eval_view`): ``clip``
    is in stored form (:func:`features.featurise`), ``span`` the frames of the sign in it
    and ``mirrored`` as for :func:`features.prepare`. None without a shoulder reference."""
    if features.shoulder_frame(clip) is None:
        return None
    lo, hi = token_window(span, len(clip), min_window)
    return _fit_length(_window(clip, lo, hi, mirrored), max_len)


def rest_sides(span: tuple[int, int], length: int, min_window: int) -> list[tuple[int, int]]:
    """The stretches of a dictionary clip before and after its sign that are long enough to
    cut a window from: the signer at rest."""
    sides = ((0, span[0]), (span[1], length))
    return [(a, b) for a, b in sides if b - a >= min_window]


def part_window(
    span: tuple[int, int], length: int, min_window: int, rng: np.random.Generator
) -> tuple[int, int] | None:
    """A random window that holds a part of a clip's sign from one side of its middle: no
    longer than half the span, reaching at most half out of it, and never across the
    middle, where the sign may be whole without the movement to and from rest (as corpus
    tokens are). None when the sign is too short for such a window."""
    s0, s1 = span
    if s1 - s0 < 2 * min_window:
        return None
    n = int(rng.integers(min_window, (s1 - s0) // 2 + 1))
    middle = (s0 + s1) // 2
    if rng.integers(2):
        first, last = max(0, s0 - n // 2), middle - n
    else:
        first, last = middle, max(middle, min(length, s1 + n // 2) - n)
    lo = int(rng.integers(first, last + 1))
    return lo, lo + n


# Window lengths ``spot`` classifies, in frames at the model frame rate (25 fps: 0.5 to
# 1.9 s), and the frames between its steps. Corpus tokens are mostly shorter than the
# shortest and are widened to it (min_window); a sign made from rest and back takes the
# longer ones.
SPOT_LENGTHS = (12, 18, 26, 36, 48)
SPOT_STRIDE = 3


def stream_window(
    span: tuple[int, int], length: int, alone: bool, rng: np.random.Generator
) -> tuple[int, int]:
    """A window as ``spot`` cuts them that shows the sign of a clip: one of SPOT_LENGTHS
    that holds the span, anywhere it does so, give or take the frames between two steps.
    ``alone`` says that the clip holds nothing but this sign and rest (a dictionary clip):
    then every length that holds the span is drawn from, as live the longest window that
    shows a sign is the one reported; otherwise only the shortest, because what surrounds
    a corpus token is other signs. A sign longer than the longest window is shown by a
    window inside it, which is all a stream shows of it at once."""
    s0, s1 = span
    fits = [n for n in SPOT_LENGTHS if n >= s1 - s0]
    if not fits:
        n = max(SPOT_LENGTHS)
        first, last = s0, s1 - n
    else:
        inside = [n for n in fits if n <= length] if alone else []
        # A clip too short for any of them is taken whole.
        n = inside[int(rng.integers(len(inside)))] if inside else min(fits[0], length)
        slack = SPOT_STRIDE - 1
        first, last = s1 - n - slack, s0 + slack
    lo = int(rng.integers(max(0, first), min(length - n, last) + 1))
    return lo, lo + n


def off_windows(span: tuple[int, int], length: int, view: str) -> list[tuple[int, int, int]]:
    """Where windows as ``spot`` cuts them show no sign in a dictionary clip, as (first
    start, last start, frames) for each of SPOT_LENGTHS that has such a place. "rest":
    wholly before or after the sign. "part": over one end of the sign, holding at least a
    frame and at most a third of it, which is the movement from or to rest and not yet a
    sign; windows that hold more are trained on as neither."""
    s0, s1 = span
    third = (s1 - s0) // 3
    out = []
    for n in SPOT_LENGTHS:
        if view == "rest":
            places = [(0, s0 - n), (s1, length - n)]
        else:  # ends in (s0, s0 + third], or starts in [s1 - third, s1)
            places = [(max(0, s0 + 1 - n), s0 + third - n), (s1 - third, min(s1 - 1, length - n))]
        out += [(a, b, n) for a, b in places if b >= a]
    return out


def train_view(
    store: Store, i: int, cfg: TrainConfig, rng: np.random.Generator, view: str = "sign"
) -> np.ndarray:
    """A randomly perturbed view of a clip: boundaries, speed, geometry, dropped points.
    The views "rest" and "part" are not of the clip's sign but examples of no sign from a
    dictionary clip: a window of the rest before or after the sign (:func:`rest_sides`), as
    long as windows of signs are, and a window with only a part of the sign
    (:func:`part_window`)."""
    clip = store.clip(i)
    span = store.items[i]["span"]
    if cfg.spot_windows and view != "sign":
        places = off_windows(span, len(clip), view)
        if not places:
            raise DataFormatError(f"clip without a {view} window to train on")
        first, last, n = places[int(rng.integers(len(places)))]
        lo = int(rng.integers(first, last + 1))
        hi = lo + n
    elif cfg.spot_windows:
        alone = store.meta.get("source_kind") == "dictionary"
        lo, hi = stream_window(span, len(clip), alone, rng)
    elif view == "rest":
        sides = rest_sides(span, len(clip), cfg.min_window)
        r0, r1 = sides[int(rng.integers(len(sides)))]
        n = int(rng.integers(cfg.min_window, min(r1 - r0, cfg.net.max_len) + 1))
        lo = int(rng.integers(r0, r1 - n + 1))
        hi = lo + n
    elif view == "part":
        cut = part_window(span, len(clip), cfg.min_window, rng)
        if cut is None:
            raise DataFormatError("sign too short to train on a part of it")
        lo, hi = cut
    else:
        w0, w1 = token_window(span, len(clip), cfg.min_window)
        # Start and end each move in or out by up to the jitter share of the token window,
        # so the test window is the centre of what training sees.
        j = int(math.floor(cfg.boundary_jitter * (w1 - w0)))
        lo = int(rng.integers(max(0, w0 - j), w0 + j + 1))
        hi = int(rng.integers(max(lo + 1, w1 - j), max(lo + 1, min(len(clip), w1 + j)) + 1))
    clip = _window(clip, lo, hi, features.mirror_for_hands(store.items[i].get("hands")))
    if cfg.webcam > 0 and view == "sign" and rng.random() < cfg.webcam:
        clip = webcam.degrade(clip, webcam.draw(rng), rng, float(store.meta.get("fps", 25.0)))
    if cfg.both_views and rng.integers(2):
        clip = features.mirror(clip)
    speed = rng.uniform(*cfg.speed)
    m = max(1, int(round(len(clip) / speed)))
    clip = clip[np.minimum((np.arange(m) * speed).astype(np.int64), len(clip) - 1)]
    if cfg.frame_drop > 0 and len(clip) > 4:
        keep = rng.random(len(clip)) >= cfg.frame_drop
        if keep.sum() >= 2:
            clip = clip[keep]
    clip = clip.copy()
    if cfg.proportions and view == "sign":
        clip = proportions(clip, rng)
    a = math.radians(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    s = rng.uniform(*cfg.scale)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32) * s
    rot[0] *= rng.uniform(*cfg.stretch)
    clip = clip @ rot.T + rng.uniform(-cfg.shift, cfg.shift, size=2).astype(np.float32)
    if cfg.hand_drop > 0:
        for part in ("right_hand", "left_hand"):
            drop = rng.random(len(clip)) < cfg.hand_drop
            clip[drop, features.SLICES[part]] = np.nan
    return _fit_length(clip.astype(np.float32), cfg.net.max_len)


_POSE0 = features.SLICES["pose"].start
_ARM = [_POSE0 + 13, _POSE0 + 14, _POSE0 + 15, _POSE0 + 16]  # elbows, wrists
_SHOULDERS = [_POSE0 + features.L_SHOULDER, _POSE0 + features.R_SHOULDER]
_HEAD = list(range(_POSE0, _POSE0 + 11)) + list(range(features.SLICES["lips"].start, features.SLICES["lips"].stop))


def proportions(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Body proportions of another signer, on a normalised view (shoulder-width units):
    (a) both hands scaled about their own wrist by one factor, log-uniform in [0.8, 1.25];
    (b) elbows, wrists and all hand points scaled about the shoulder midpoint by
    independent x and y factors, uniform in [0.9, 1.1] (reach, and where the hands sit
    against the face; face and lips stay); (c) the head (pose points 0-10 and the lips)
    moved vertically by up to 0.1 shoulder widths and scaled about its own centroid by
    [0.85, 1.15]. Missing (NaN) points stay missing."""
    out = clip.copy()
    f = math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
    sx, sy = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    dy, hs = rng.uniform(-0.1, 0.1), rng.uniform(0.85, 1.15)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for part in ("right_hand", "left_hand"):  # (a)
            sl = features.SLICES[part]
            wrist = out[:, sl.start : sl.start + 1]
            out[:, sl] = wrist + (out[:, sl] - wrist) * f
        mid = np.nanmean(out[:, _SHOULDERS], axis=1, keepdims=True)  # (b), per frame
        mid = np.where(np.isfinite(mid), mid, 0.0)
        arm = _ARM + list(range(features.SLICES["left_hand"].stop))
        out[:, arm] = mid + (out[:, arm] - mid) * np.array([sx, sy], np.float32)
        c = np.nanmean(out[:, _HEAD], axis=1, keepdims=True)  # (c)
        c = np.where(np.isfinite(c), c, 0.0)
        out[:, _HEAD] = c + (out[:, _HEAD] - c) * hs + np.array([0.0, dy], np.float32)
    return out.astype(np.float32)


def collate(clips: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    t = max(len(c) for c in clips)
    x = np.full((len(clips), t, features.N_POINTS, 2), np.nan, np.float32)
    mask = np.zeros((len(clips), t), bool)
    for k, c in enumerate(clips):
        x[k, : len(c)] = c
        mask[k, : len(c)] = True
    return torch.from_numpy(x), torch.from_numpy(mask)


# -------------------------------------------------------------------------- training


@dataclass
class Example:
    store: Store
    index: int
    label: int
    view: str = "sign"  # what of the clip is trained on (train_view)


def _lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA, then Apple's Metal (MPS), then the CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


_OPEN_STORES: dict[str, Store] = {}


def _store_at(root: str) -> Store:
    """Stores are memory-mapped; worker processes open their own mapping by path."""
    if root not in _OPEN_STORES:
        from .store import open_store

        _OPEN_STORES[root] = open_store(Path(root))
    return _OPEN_STORES[root]


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lam * g, None


class _Batches(torch.utils.data.Dataset):
    """Every training batch of a run, epoch after epoch, as one sequence.

    Shuffling and augmentation are seeded per (run, epoch, batch), so results do not depend
    on the number of worker processes, and one loader serves the whole run: worker processes
    start once rather than once per epoch.
    """

    def __init__(
        self,
        refs: list[tuple[str, int, str]],
        labels: np.ndarray,
        cfg: TrainConfig,
        seed: int,
        signers: np.ndarray | None = None,
    ) -> None:
        self.refs, self.labels, self.cfg, self.seed = refs, labels, cfg, seed
        self.signers = signers if signers is not None else np.full(len(refs), -1, np.int64)
        self.per_epoch = max(1, len(refs) // cfg.batch_size)
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return self.per_epoch * self.cfg.epochs

    def order(self, epoch: int) -> np.ndarray:
        if self._order is None or self._order[0] != epoch:
            perm = np.random.default_rng([self.seed, epoch]).permutation(len(self.refs))
            self._order = (epoch, perm)
        return self._order[1]

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        epoch, b = divmod(k, self.per_epoch)
        rng = np.random.default_rng([self.seed, epoch, b, 1])
        idx = self.order(epoch)[b * self.cfg.batch_size : (b + 1) * self.cfg.batch_size]
        clips = [
            train_view(_store_at(root), item, self.cfg, rng, view)
            for root, item, view in (self.refs[i] for i in idx)
        ]
        x, mask = collate(clips)
        return x, mask, torch.from_numpy(self.labels[idx]).long(), torch.from_numpy(self.signers[idx]).long()


def train_model(
    examples: list[Example],
    n_classes: int,
    cfg: TrainConfig,
    seed: int,
    init_backbone: dict[str, torch.Tensor] | None = None,
    log: Callable[[str], None] | None = None,
    select: Callable[[SignNet], float] | None = None,
    aux_classes: list[int] | None = None,
    adv_signers: set[str] | None = None,
) -> tuple[SignNet, int, float | None]:
    """Train and return the model, the epoch whose weights it holds and their score.

    With ``select`` (a score on validation data, higher is better), the model is scored
    every ``cfg.val_every`` epochs and after the last, and the best-scoring weights are
    returned; otherwise the weights of the last epoch and no score. A loaded backbone
    trains at ``cfg.backbone_lr_scale`` times ``cfg.lr``, the classifier at ``cfg.lr``.
    """
    if not examples:
        raise DataFormatError("no training examples")
    torch.manual_seed(seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)
    model = SignNet(n_classes, cfg.net)
    if init_backbone is not None:
        model.load_backbone(init_backbone)
    # Joint training: examples labelled n_classes + offset_j + c belong to auxiliary store j and
    # train its own head; our head sees only our examples.
    aux_heads = nn.ModuleList(nn.Linear(cfg.net.dim, k) for k in (aux_classes or []))
    model.aux_heads = aux_heads
    # Signer-adversarial head (cfg.adversary): signers of the corpus training items, by index.
    signer_ids = sorted(adv_signers or ()) if cfg.adversary > 0 else []
    if signer_ids:
        model.adv_head = nn.Linear(cfg.net.dim, len(signer_ids))
    model.to(device)
    groups: dict[tuple[bool, float], list[nn.Parameter]] = {}
    for n, p in model.named_parameters():
        decays = p.ndim >= 2 and n != "pos"
        scale = (
            cfg.backbone_lr_scale
            if init_backbone is not None and not n.startswith("head.")
            else 1.0
        )
        groups.setdefault((decays, scale), []).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": ps, "weight_decay": cfg.weight_decay if decays else 0.0, "scale": scale}
            for (decays, scale), ps in groups.items()
        ],
        lr=cfg.lr,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    loss_none = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing, reduction="none")
    steps_per_epoch = max(1, len(examples) // cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    warmup = steps_per_epoch * cfg.warmup_epochs
    labels = np.array([e.label for e in examples])
    refs = []
    for e in examples:
        _OPEN_STORES.setdefault(str(e.store.root), e.store)
        refs.append((str(e.store.root), e.index, e.view))
    sig = None
    if signer_ids:
        si = {s_: i for i, s_ in enumerate(signer_ids)}
        sig = np.array([si.get(e.store.items[e.index].get("signer_id"), -1) for e in examples], np.int64)
    data = _Batches(refs, labels, cfg, seed, sig)
    adv_hits = adv_seen = 0
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=None,
        shuffle=False,
        num_workers=cfg.workers,
        persistent_workers=False,
        prefetch_factor=4 if cfg.workers else None,
    )
    model.train()
    t0 = time.perf_counter()
    losses: list[torch.Tensor] = []
    best: tuple[float, int, dict[str, torch.Tensor]] | None = None
    for k, (x, mask, y, s_) in enumerate(loader):
        for g in opt.param_groups:
            g["lr"] = _lr_at(k, total, warmup, cfg.lr) * g["scale"]
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        if signer_ids:
            # DANN: the signer head learns at full rate; the backbone gets its gradient
            # reversed and scaled by a weight that ramps 0 -> cfg.adversary (2/(1+e^-10p)-1).
            s_ = s_.to(device)
            e0 = model.embed_clip(x, mask)
            lam = cfg.adversary * (2.0 / (1.0 + math.exp(-10.0 * k / max(1, total))) - 1.0)
            logits = model.adv_head(_GradReverse.apply(e0, lam))
            has = (s_ >= 0).float()
            adv = (loss_none(logits, s_.clamp(min=0)) * has).sum() / has.sum().clamp(min=1)
            if (k + 1) > total - data.per_epoch:  # signer-head accuracy over the last epoch
                adv_hits += int(((logits.argmax(1) == s_) & (s_ >= 0)).sum())
                adv_seen += int((s_ >= 0).sum())
            e = model.head_drop(e0)
            if aux_classes:
                raise ConfigError("adversary and auxiliary stores are not combined")
            loss = loss_fn(model.head(e), y) + adv
        elif aux_classes:
            # Fixed shapes (no boolean indexing): MPS would compile a new graph per batch.
            e = model.head_drop(model.embed_clip(x, mask))
            own = (y < n_classes).float()
            per = loss_none(model.head(e), torch.where(y < n_classes, y, torch.zeros_like(y)))
            loss = (per * own).sum() / own.sum().clamp(min=1)
            lo = n_classes
            for n_aux, h in zip(aux_classes, model.aux_heads):
                sel = (y >= lo) & (y < lo + n_aux)
                per = loss_none(h(e), torch.where(sel, y - lo, torch.zeros_like(y)))
                loss = loss + (per * sel.float()).sum() / sel.float().sum().clamp(min=1)
                lo += n_aux
        else:
            loss = loss_fn(model(x, mask), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(loss.detach())
        if (k + 1) % data.per_epoch == 0:
            if log:
                mean_loss = float(torch.stack(losses).mean())
                log(
                    f"epoch {(k + 1) // data.per_epoch}/{cfg.epochs} loss {mean_loss:.4f} "
                    f"({time.perf_counter() - t0:.0f} s, {device.type})"
                )
            losses, t0 = [], time.perf_counter()
            epoch = (k + 1) // data.per_epoch
            if select is not None and (epoch % cfg.val_every == 0 or epoch == cfg.epochs):
                score = select(model)
                if not math.isfinite(score):  # a diverged model never wins
                    score = -math.inf
                model.train()
                if log:
                    log(f"epoch {epoch}: validation score {score:.4f}")
                # Ties go to the later epoch, which has had more of the schedule.
                if best is None or score >= best[0]:
                    state = {
                        n: t.detach().cpu().clone()
                        for n, t in model.state_dict().items()
                        if not n.startswith(("aux_heads.", "adv_head."))
                    }
                    best = (score, epoch, state)
    model = model.cpu()
    if aux_classes:
        # Scratch hook (SW-phon sanity figure): keep the auxiliary heads in a side file before they are dropped.
        side = os.environ.get("FINSL_AUX_HEADS_OUT")
        if side:
            torch.save({"aux_classes": list(aux_classes), "state": model.aux_heads.state_dict()}, side)
        del model.aux_heads
    if signer_ids:
        del model.adv_head
        model.adversary_report = {
            "signers": len(signer_ids),
            "signer_head_accuracy_last_epoch": round(adv_hits / max(1, adv_seen), 4),
            "chance": round(1 / len(signer_ids), 4),
        }
    if best is None:
        return model, cfg.epochs, None
    model.load_state_dict(best[2])
    return model, best[1], best[0]


@torch.no_grad()
def predict(
    model: SignNet,
    store: Store,
    indices: list[int],
    min_window: int,
    batch: int = 256,
    device: str = "auto",
) -> np.ndarray:
    """Class probabilities (n, classes) for clips evaluated on their token window."""
    dev = resolve_device(device)
    was = next(model.parameters()).device
    model.eval().to(dev)
    out = []
    for b in range(0, len(indices), batch):
        x, mask = collate(
            [eval_view(store, i, model.cfg.max_len, min_window) for i in indices[b : b + batch]]
        )
        out.append(torch.softmax(model(x.to(dev), mask.to(dev)), dim=-1).float().cpu().numpy())
    model.to(was)
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features), np.float32)


# ----------------------------------------------------------------------- pretraining


def pretrain(
    store: Store,
    cfg: TrainConfig,
    out: Path,
    seed: int = 0,
    holdout_signers: int = 3,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train on a pretraining store and save the backbone; a few signers are held out to
    show that pretraining learned something that generalises across signers."""
    if cfg.lr_candidates:
        raise ConfigError("pretraining trains at lr; lr_candidates is for cross-validation")
    if cfg.background:
        raise ConfigError("background is for a final fit (`finsl model fit`)")
    if cfg.both_views:
        raise ConfigError("both_views is for a final fit (`finsl model fit`)")
    if cfg.dictionary_repeat != 1:
        raise ConfigError("dictionary_repeat is for a final fit (`finsl model fit`)")
    labels = sorted({it["label"] for it in store.items})
    lab = {k: i for i, k in enumerate(labels)}
    signers = sorted({it["signer_id"] for it in store.items})
    if not 0 < holdout_signers < len(signers):
        raise ConfigError(
            f"cannot hold out {holdout_signers} of {len(signers)} pretraining signers"
        )
    held = set(np.random.default_rng(seed).choice(signers, holdout_signers, replace=False))
    train_ex = [
        Example(store, i, lab[it["label"]])
        for i, it in enumerate(store.items)
        if it["signer_id"] not in held
    ]
    test_idx = [i for i, it in enumerate(store.items) if it["signer_id"] in held]
    model, _, _ = train_model(train_ex, len(labels), cfg, seed, log=log)
    probs = predict(model, store, test_idx, cfg.min_window, device=cfg.device)
    y = np.array([lab[store.items[i]["label"]] for i in test_idx])
    top = topk_hits(probs, y)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "finsl.backbone/1",
            "net": cfg.net.to_dict(),
            "layout": store.meta["layout"],
            "fps": store.meta["fps"],
            "state": model.backbone_state(),
        },
        out / "backbone.pt",
    )
    report = {
        "schema": "finsl.pretrain/1",
        "store": _store_ref(store),
        "classes": len(labels),
        "train_items": len(train_ex),
        "holdout_signers": sorted(held),
        "holdout_items": len(test_idx),
        "holdout_top1": round(float(top[1].mean()), 4) if len(y) else None,
        "holdout_top5": round(float(top[5].mean()), 4) if len(y) else None,
        "seed": seed,
        "config": cfg.to_dict(),
        "device": resolve_device(cfg.device).type,
        "torch_version": torch.__version__,
        "backbone_sha256": sha256_file(out / "backbone.pt"),
        "code_version": __version__,
        "generated_at": utc_now(),
    }
    write_json(out / "pretrain.json", report)
    return report


def load_backbone(path: Path, cfg: TrainConfig, store: Store) -> dict[str, torch.Tensor]:
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if doc.get("schema") != "finsl.backbone/1":
        raise DataFormatError(f"{path}: not a finsl backbone")
    # Shapes must match; dropout rates and the hand-centric inputs (whose new input weights
    # start at zero, see SignNet.load_backbone) may differ.
    shape = ("dim", "blocks", "heads", "ff_mult", "kernel", "max_len")
    if any(doc["net"].get(k) != getattr(cfg.net, k) for k in shape) or (
        doc["net"].get("hand_centric", False) and not cfg.net.hand_centric
    ):
        raise ConfigError(f"{path}: network settings differ from the configuration's")
    if doc["layout"] != store.meta["layout"] or float(doc["fps"]) != float(store.meta["fps"]):
        raise DataFormatError(f"{path}: feature layout or frame rate differs from the store's")
    state: dict[str, torch.Tensor] = doc["state"]
    return state


# -------------------------------------------------------------------- deployable model

MODEL_SCHEMA = "finsl.sign-model/1"
# The same with one more network output after the signs: "no sign".
BACKGROUND_MODEL_SCHEMA = "finsl.sign-model/2"


def background_examples(
    corpus: Store,
    dictionary: Store | None,
    lab: dict[str, int],
    n: int,
    cfg: TrainConfig,
    rng: np.random.Generator,
    background_store: Store | None = None,
) -> tuple[list[Example], dict[str, int]]:
    """``n`` examples of the "no sign" class (label ``len(lab)``) and how many of each kind.

    The kinds have equal shares. With a dictionary store, two are windows cut anew every
    epoch from a dictionary clip (whether its sign is in the vocabulary or not): the rest
    before and after the sign, and a part of the sign; sliding over a stream, a model sees
    far more of these than of whole signs. With ``background_store`` (a corpus store of
    what is not a sign, such as the stretches between annotated tokens), one is its items,
    as far as it has that many. The remaining share is signs outside the vocabulary: every
    such dictionary clip (they are few, and made from rest like live signs), then tokens
    of ``corpus`` drawn at random, whatever their category. Corpus tokens without a fold
    are left out, as they are from the signs. Without ``cfg.background_windows`` there are
    no windows of rest or parts, only whole clips.
    """
    from ..data.manifest import DICTIONARY_SOURCES

    label = len(lab)
    windows: dict[str, list[Example]] = {"rest": [], "part": []}
    cited: list[Example] = []
    clips = []
    if dictionary is not None:
        clips = [
            (i, it)
            for i, it in enumerate(dictionary.items)
            if it.get("fold") is None and it.get("source") in DICTIONARY_SOURCES
        ]
        cited = [Example(dictionary, i, label) for i, it in clips if it["label"] not in lab]
    usable: dict[str, list[int]]
    if not cfg.background_windows:
        usable = {"rest": [], "part": []}
    elif cfg.spot_windows:
        usable = {
            view: [i for i, it in clips if off_windows(it["span"], it["length"], view)]
            for view in windows
        }
    else:
        usable = {
            "rest": [i for i, it in clips if rest_sides(it["span"], it["length"], cfg.min_window)],
            "part": [i for i, it in clips if it["span"][1] - it["span"][0] >= 2 * cfg.min_window],
        }
    kinds_of_window = 2 * (dictionary is not None and cfg.background_windows)
    share = n // (kinds_of_window + (background_store is not None) + 1)
    for view, of in usable.items():
        if of and dictionary is not None:  # with replacement: each use is another window
            windows[view] = [
                Example(dictionary, int(i), label, view) for i in rng.choice(of, share)
            ]
    rest, part = windows["rest"], windows["part"]

    def tokens_of(store: Store, k: int) -> list[Example]:
        found = [
            Example(store, i, label)
            for i, it in enumerate(store.items)
            if it["label"] not in lab and it.get("fold") is not None
        ]
        return [found[i] for i in rng.permutation(len(found))[:k]]

    stored = tokens_of(background_store, share) if background_store is not None else []
    left = n - len(rest) - len(part) - len(stored)
    cited = [cited[i] for i in rng.permutation(len(cited))[:left]]
    tokens = tokens_of(corpus, left - len(cited))
    kinds = {
        "rest_windows": len(rest),
        "part_windows": len(part),
        "background_store_items": len(stored),
        "other_dictionary_signs": len(cited),
        "other_corpus_tokens": len(tokens),
    }
    return rest + part + stored + cited + tokens, kinds


def fit(
    corpus: Store,
    vocabulary: list[str],
    glosses: dict[str, str],
    cfg: TrainConfig,
    out: Path,
    *,
    seed: int = 0,
    backbone: Path | None = None,
    dictionary: Store | None = None,
    background_store: Store | None = None,
    aux_stores: list[Store] | None = None,
    extra_stores: list[Store] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train one model on the corpus tokens of every fold (plus dictionary clips) and save
    it as ``model.pt`` for recognition (``finsl demo``).

    Nothing is held out, so the model has no accuracy figure of its own: cross-validation
    with the same settings is its estimate. Training runs for ``cfg.epochs`` at ``cfg.lr``
    and keeps the last epoch; give the rate and epoch count that cross-validation chose.
    The file holds everything recognition needs: network settings, feature layout, frame
    rate, ``min_window``, the signs in output order and how often each was trained on.

    With ``cfg.background`` above 0 the model gets one more output after the signs, "no
    sign" (:func:`background_examples`); ``background_store`` is a corpus store of what is
    not a sign, which gives a fixed share of those examples.
    """
    if corpus.meta.get("source_kind") != "corpus":
        raise DataFormatError(f"{corpus.root}: not a corpus store")
    if cfg.lr_candidates:
        raise ConfigError(
            "a final fit trains at one rate: give the one cross-validation chose as lr "
            "(--lr) instead of lr_candidates"
        )
    lab = {s: i for i, s in enumerate(vocabulary)}
    # With cfg.val_groups: the signers of that many recording groups of the training signers
    # are held out, and the epoch (checked every val_every) whose weights give their tokens'
    # true signs the highest class-balanced log-probability is kept instead of the last.
    train_idx = [i for i, it in enumerate(corpus.items) if it["label"] in lab and it.get("fold") is not None]
    val_signers: set[str] = set()
    if cfg.select_epoch and cfg.val_groups:
        val_signers = _validation_split(corpus.items, train_idx, cfg.val_groups, np.random.default_rng([seed, 7]))
    val_idx = [i for i in train_idx if corpus.items[i]["signer_id"] in val_signers]
    examples = [
        Example(corpus, i, lab[corpus.items[i]["label"]])
        for i in train_idx
        if corpus.items[i]["signer_id"] not in val_signers
    ]
    dict_ex = dictionary_examples(dictionary, lab, set())
    examples += dict_ex * cfg.dictionary_repeat
    # Extra stores: more tokens of our signs (such as examples mined from captioned video),
    # trained on like corpus tokens and counted in the prior.
    extra_counts: dict[str, int] = {}
    for st in extra_stores or []:
        if st.meta["layout"] != corpus.meta["layout"]:
            raise DataFormatError(f"{st.root}: not of the corpus store's layout")
        ex = [Example(st, i, lab[it["label"]]) for i, it in enumerate(st.items) if it["label"] in lab]
        examples += ex; extra_counts[str(st.root)] = len(ex)
    counts = np.bincount([e.label for e in examples], minlength=len(vocabulary))
    if (counts == 0).any():
        missing = [s for s, c in zip(vocabulary, counts, strict=True) if c == 0]
        raise DataFormatError(f"no training clips for signs {missing}")
    kinds: dict[str, int] = {}
    if background_store is not None and not cfg.background:
        raise ConfigError("a background store needs the background setting above 0")
    if cfg.background:
        if background_store is not None and (
            background_store.meta.get("source_kind") != "corpus"
            or background_store.meta["layout"] != corpus.meta["layout"]
        ):
            raise DataFormatError(f"{background_store.root}: not a corpus store of the same layout")
        negatives, kinds = background_examples(
            corpus,
            dictionary,
            lab,
            round(cfg.background * len(examples)),
            cfg,
            np.random.default_rng([seed, 2]),
            background_store,
        )
        if not negatives:
            raise DataFormatError("no clips to train the background class on")
        examples += negatives
    init = load_backbone(backbone, cfg, corpus) if backbone is not None else None
    n_own = len(vocabulary) + bool(kinds)
    aux_classes: list[int] = []
    aux_counts: dict[str, int] = {}
    lo = n_own
    for st in aux_stores or []:
        if st.meta["layout"] != corpus.meta["layout"]:
            raise DataFormatError(f"{st.root}: not of the corpus store's layout")
        labels = sorted({it["label"] for it in st.items})
        al = {k: i for i, k in enumerate(labels)}
        examples += [Example(st, i, lo + al[it["label"]]) for i, it in enumerate(st.items)]
        aux_classes.append(len(labels)); aux_counts[str(st.root)] = len(st.items); lo += len(labels)
    select = None
    if val_idx:
        y_val = np.array([lab[corpus.items[i]["label"]] for i in val_idx], np.int64)

        def select(model: SignNet) -> float:
            probs = predict(model, corpus, val_idx, cfg.min_window, device=cfg.device)
            logp = np.log(np.clip(probs[np.arange(len(y_val)), y_val], 1e-12, None))
            return _class_mean(logp, y_val)

    adv_signers = {corpus.items[i]["signer_id"] for i in train_idx if corpus.items[i]["signer_id"] not in val_signers}
    model, chosen_epoch, val_score = train_model(
        examples, n_own, cfg, seed, init, log, select=select, aux_classes=aux_classes or None,
        adv_signers=adv_signers if cfg.adversary > 0 else None,
    )
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": BACKGROUND_MODEL_SCHEMA if kinds else MODEL_SCHEMA,
            "net": cfg.net.to_dict(),
            "layout": corpus.meta["layout"],
            "fps": corpus.meta["fps"],
            "min_window": cfg.min_window,
            "signs": list(vocabulary),
            "glosses": [glosses.get(s, s) for s in vocabulary],
            "class_counts": counts.tolist(),
            # The window lengths the model is to be slid at (those of its training).
            **({"spot_lengths": list(SPOT_LENGTHS)} if kinds else {}),
            **({"both_views": True} if cfg.both_views else {}),
            "state": model.state_dict(),
        },
        out / "model.pt",
    )
    report = {
        "schema": "finsl.fit/1",
        "model_sha256": sha256_file(out / "model.pt"),
        "signs": len(vocabulary),
        "train_clips": len(examples),
        "dictionary_clips": len(dict_ex),
        "dictionary_repeat": cfg.dictionary_repeat,
        "background_clips": kinds,
        "aux_stores": aux_counts,
        "extra_stores": extra_counts,
        "validation": {"signers": len(val_signers), "tokens": len(val_idx), "chosen_epoch": chosen_epoch,
                       "score": val_score} if val_idx else None,
        "adversary": getattr(model, "adversary_report", None),
        "background_store_sha256": sha256_file(background_store.root / "store.json")
        if background_store is not None
        else None,
        "pretrained": backbone is not None,
        "seed": seed,
        "config": cfg.to_dict(),
        "fingerprint": run_fingerprint(corpus, vocabulary, cfg, dictionary, backbone),
        "device": resolve_device(cfg.device).type,
        "torch_version": torch.__version__,
        "code_version": __version__,
        "generated_at": utc_now(),
        "licence": "CC-BY-NC-SA-4.0",
    }
    write_json(out / "fit.json", report)
    return report


@dataclass
class SignModel:
    """A saved model with what recognition needs to use it."""

    net: SignNet
    fps: float
    min_window: int
    signs: list[str]
    glosses: list[str]
    log_prior: np.ndarray  # log share of each sign among the training clips of signs
    background: bool = False  # the network has a last output for "no sign"
    spot_lengths: tuple[int, ...] = SPOT_LENGTHS  # window lengths ``spot`` slides it at
    both_views: bool = False  # trained on both orientations: recognition never mirrors
    # Further fits of the same model (other seeds); their probabilities are averaged.
    more: tuple[SignNet, ...] = ()

    def probabilities(self, views: list[np.ndarray], prior_correction: bool = True) -> np.ndarray:
        """Probabilities of the signs, (views, signs), for prepared windows (see
        :func:`live_view`). With a background model a row sums to less than 1: the rest is
        the probability of no sign. ``prior_correction`` divides out how often each sign
        was trained on (as ``top1_adjusted`` in the cross-validation summary), which suits
        input where no sign is expected more than another; the weight of the signs as a
        whole against "no sign" stays as trained."""
        if not views:
            return np.zeros((0, len(self.signs)))
        x, mask = collate(views)
        total = np.zeros((len(views), len(self.signs)))
        for net in (self.net, *self.more):
            with torch.no_grad():
                logits = net(x, mask).double().numpy()
            if prior_correction:
                logits[:, : len(self.signs)] -= self.log_prior + math.log(len(self.signs))
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            total += (p / p.sum(axis=1, keepdims=True))[:, : len(self.signs)]
        return np.asarray(total / (1 + len(self.more)))

    def classify(
        self,
        clip: np.ndarray,
        span: tuple[int, int],
        mirrored: bool | None = False,
        prior_correction: bool = True,
    ) -> np.ndarray | None:
        """Probabilities of the signs for one segment (see :func:`live_view` and
        :meth:`probabilities`), or None when it has no shoulder reference. By default the
        signer is taken as right-handed: on held-out corpus tokens that costs 2 points of
        top-1 against the annotated hand, where letting the wrist motion of the segment
        decide (``mirrored`` None) costs 11."""
        view = self.view(clip, span, mirrored)
        if view is None:
            return None
        return self.probabilities([view], prior_correction)[0]

    def view(
        self, clip: np.ndarray, span: tuple[int, int], mirrored: bool | None = False
    ) -> np.ndarray | None:
        """A segment as this model is to see it (:func:`live_view`); a model trained on
        both orientations sees it as it is, whatever ``mirrored`` says."""
        if self.both_views:
            mirrored = False
        return live_view(clip, span, mirrored, self.net.cfg.max_len, self.min_window)


def load_model(path: Path) -> SignModel:
    if not path.is_file():
        raise InputMissingError(f"model not found: {path}")
    doc = torch.load(path, map_location="cpu", weights_only=True)
    schemas = (MODEL_SCHEMA, BACKGROUND_MODEL_SCHEMA)
    if not isinstance(doc, dict) or doc.get("schema") not in schemas:
        raise DataFormatError(f"{path}: not a {MODEL_SCHEMA} file (made by `finsl model fit`)")
    from .store import LAYOUT

    if doc["layout"] != LAYOUT:
        raise DataFormatError(f"{path}: feature layout differs from this code version")
    background = doc["schema"] == BACKGROUND_MODEL_SCHEMA
    net = SignNet(len(doc["signs"]) + background, NetConfig(**doc["net"]))
    net.load_state_dict(doc["state"])
    net.eval()
    counts = np.asarray(doc["class_counts"], np.float64)
    return SignModel(
        net=net,
        fps=float(doc["fps"]),
        min_window=int(doc["min_window"]),
        signs=list(doc["signs"]),
        glosses=list(doc["glosses"]),
        log_prior=np.log(counts / counts.sum()),
        background=background,
        spot_lengths=tuple(doc.get("spot_lengths") or SPOT_LENGTHS),
        both_views=bool(doc.get("both_views")),
    )


def load_models(paths: list[Path]) -> SignModel:
    """Several fits of one model (the same settings and data, other seeds) as one model
    whose probabilities are their average, which is steadier than any one of them."""
    first, *others = [load_model(p) for p in paths]
    for path, m in zip(paths[1:], others, strict=True):
        same = (
            (m.signs, m.fps, m.min_window, m.background, m.spot_lengths, m.both_views, m.net.cfg)
            == (
                first.signs,
                first.fps,
                first.min_window,
                first.background,
                first.spot_lengths,
                first.both_views,
                first.net.cfg,
            )
        ) and np.allclose(m.log_prior, first.log_prior)
        if not same:
            raise ConfigError(f"{path}: not another fit of the model in {paths[0]}")
    return replace(first, more=tuple(m.net for m in others))


# ------------------------------------------------------------------ cross-validation


def topk_hits(
    probs: np.ndarray, y: np.ndarray, ks: tuple[int, ...] = (1, 5)
) -> dict[int, np.ndarray]:
    order = np.argsort(-probs, axis=1)
    return {k: (order[:, :k] == y[:, None]).any(axis=1) for k in ks}


def vocabulary_from_audit(audit: dict[str, Any]) -> list[str]:
    """Candidate sign IDs in ranking order; the ranking is fixed before testing."""
    cands = sorted(audit.get("candidates") or [], key=lambda c: c["rank"])
    ids = [c["sign_id"] for c in cands if c.get("sign_id")]
    if len(ids) != len(cands):
        raise DataFormatError("audit lists candidates without a Signbank ID")
    return ids


def _digest(doc: Any) -> str:
    return sha256_text(json_text(doc))


# Settings that change how fast a run goes but not what it learns.
_RUNTIME_SETTINGS = ("device", "workers", "threads")


def run_fingerprint(
    corpus: Store,
    vocabulary: list[str],
    cfg: TrainConfig,
    dictionary: Store | None,
    backbone: Path | None,
) -> dict[str, Any]:
    """Everything a saved run's result depends on; a run is reused only if it matches."""
    learn = {k: v for k, v in cfg.to_dict().items() if k not in _RUNTIME_SETTINGS}
    # Settings at their defaults, or without effect on this arm, are left out, so that runs
    # saved before they existed (and scratch runs) still match. min_window always stays in:
    # it came with the annotated-hand mirroring and the new jitter, so runs made before it
    # never match.
    if not learn["lr_candidates"]:
        del learn["lr_candidates"]
    else:
        del learn["lr"]  # the candidates replace it
    if learn["backbone_lr_scale"] == 1.0 or backbone is None:
        del learn["backbone_lr_scale"]
    if not learn["background"]:
        del learn["background"]
    if not learn["spot_windows"]:
        del learn["spot_windows"]
    if learn["background_windows"]:
        del learn["background_windows"]
    if not learn["both_views"]:
        del learn["both_views"]
    if learn["dictionary_repeat"] == 1:
        del learn["dictionary_repeat"]
    if not learn["proportions"]:
        del learn["proportions"]
    if not learn["adversary"]:
        del learn["adversary"]
    if not learn["select_epoch"]:
        del learn["select_epoch"]
    return {
        "vocabulary_sha256": _digest(vocabulary),
        "train_config_sha256": _digest(learn),
        "corpus_store_sha256": sha256_file(corpus.root / "store.json"),
        "dictionary_store_sha256": sha256_file(dictionary.root / "store.json")
        if dictionary is not None
        else None,
        "backbone_sha256": sha256_file(backbone) if backbone is not None else None,
    }


def _check_fingerprint(run: dict[str, Any], want: dict[str, Any], where: Path) -> None:
    got = run.get("fingerprint")
    if got != want:
        diff = sorted(k for k in want if (got or {}).get(k) != want[k])
        raise ConfigError(
            f"{where}: saved run was made with different inputs ({', '.join(diff) or 'none recorded'}); "
            "use a new output directory or remove the stale runs"
        )


def signer_group(signer_id: str) -> str:
    """Recording group of a corpus signer: the ID up to its last underscore, which for
    CFinSL (``cfinsl-<year>_<pair>_<n>``) is the pair that was recorded together."""
    return signer_id.rsplit("_", 1)[0]


def _validation_split(
    items: list[dict[str, Any]], train_idx: list[int], n_groups: int, rng: np.random.Generator
) -> set[str]:
    """Signers of ``n_groups`` recording groups drawn from the training items."""
    groups = sorted({signer_group(items[i]["signer_id"]) for i in train_idx})
    if n_groups >= len(groups):
        raise ConfigError(f"cannot hold out {n_groups} of {len(groups)} training groups")
    held = set(rng.choice(groups, n_groups, replace=False).tolist())
    return {items[i]["signer_id"] for i in train_idx if signer_group(items[i]["signer_id"]) in held}


def _check_dictionary_store(store: Store) -> None:
    if store.meta.get("source_kind") != "dictionary":
        raise DataFormatError(f"{store.root}: not a dictionary store")
    if store.meta.get("span_rule") != span_rule():
        # Without the rule its spans are whole clips, rests included, which a model sees as
        # one long sign; with other settings they are not the signs the live demo cuts.
        raise DataFormatError(
            f"{store.root}: its clip spans were not cut with the current segmenter settings; "
            "rebuild it with `finsl model store dictionary`"
        )


def dictionary_examples(
    dictionary: Store | None,
    lab: dict[str, int],
    exclude_signers: set[str],
    held_out: Store | None = None,
) -> list[Example]:
    """Training-only dictionary clips: dictionary sources, no fold, and no clip of a signer
    who is being tested (a dictionary model may also appear in the corpus). With
    ``held_out`` (the citation test store), no clip of it and no other recording of one of
    its signs by the same signer is trained on."""
    if dictionary is None:
        return []
    from ..data.manifest import DICTIONARY_SOURCES

    _check_dictionary_store(dictionary)
    held = held_out.items if held_out is not None else []
    held_clips = {it["clip_id"] for it in held}
    held_signers: dict[str, set[str | None]] = {}
    for it in held:
        held_signers.setdefault(it["label"], set()).add(it.get("signer_id"))

    def same_signer_held(it: dict[str, Any]) -> bool:
        # An unknown signer (None) on either side may be anyone, so it matches every signer.
        signers = held_signers.get(it["label"], set())
        return bool(signers) and (
            it.get("signer_id") is None or None in signers or it.get("signer_id") in signers
        )

    return [
        Example(dictionary, i, lab[it["label"]])
        for i, it in enumerate(dictionary.items)
        if it["label"] in lab
        and it.get("fold") is None
        and it.get("source") in DICTIONARY_SOURCES
        and it.get("signer_id") not in exclude_signers
        and it["clip_id"] not in held_clips
        and not same_signer_held(it)
    ]


def cross_validate(
    corpus: Store,
    vocabulary: list[str],
    cfg: TrainConfig,
    out: Path,
    *,
    seeds: list[int],
    arms: dict[str, Path | None],
    dictionary: Store | None = None,
    citation: Store | None = None,
    folds: list[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Train and test one model per (arm, seed, fold); save probabilities per run.

    ``arms`` maps an arm name to a backbone file, or None for random initialisation.
    Finished runs (``probs.npz`` present) made with the same inputs are reused, so an
    interrupted job can resume; runs made with other inputs are refused.

    ``citation`` is a dictionary store whose clips no run trains on (nor other recordings of
    the same sign by the same signer from ``dictionary``): every run's model also predicts
    them (``citation_probs.npz``). Citation forms signed from rest are the condition of live
    use, which corpus tokens cut from continuous signing are not.
    """
    if corpus.meta.get("source_kind") != "corpus":
        raise DataFormatError(f"{corpus.root}: not a corpus store")
    if len(cfg.lr_candidates) > 1 and not cfg.val_groups:
        raise ConfigError("choosing among several lr_candidates needs val_groups")
    if cfg.background:
        # The summary scores sign against sign; a "no sign" class needs a test of its own.
        raise ConfigError("background is for a final fit (`finsl model fit`)")
    if cfg.both_views:
        raise ConfigError("both_views is for a final fit (`finsl model fit`)")
    if cfg.dictionary_repeat != 1:
        raise ConfigError("dictionary_repeat is for a final fit (`finsl model fit`)")
    cit_idx: list[int] = []
    cit_ref: dict[str, Any] | None = None
    if citation is not None:
        _check_dictionary_store(citation)
        cit_idx = [i for i, it in enumerate(citation.items) if it["label"] in set(vocabulary)]
        cit_ref = _citation_ref(citation)
    lab = {s: i for i, s in enumerate(vocabulary)}
    items = corpus.items
    in_vocab = [
        i for i, it in enumerate(items) if it["label"] in lab and it.get("fold") is not None
    ]
    backbones = {a: (load_backbone(p, cfg, corpus) if p else None) for a, p in arms.items()}
    prints = {a: run_fingerprint(corpus, vocabulary, cfg, dictionary, p) for a, p in arms.items()}
    done = []
    for seed in seeds:
        for fold in folds if folds is not None else range(N_FOLDS):
            test_idx = [i for i in in_vocab if items[i]["fold"] == fold]
            test_signers = {items[i]["signer_id"] for i in test_idx}
            train_idx = [i for i in in_vocab if items[i]["fold"] != fold]
            val_signers: set[str] = set()
            if cfg.val_groups:
                rng = np.random.default_rng([seed, fold])
                val_signers = _validation_split(items, train_idx, cfg.val_groups, rng)
            val_idx = [i for i in train_idx if items[i]["signer_id"] in val_signers]
            train_ex = [
                Example(corpus, i, lab[items[i]["label"]])
                for i in train_idx
                if items[i]["signer_id"] not in val_signers
            ]
            overlap = test_signers & {items[e.index]["signer_id"] for e in train_ex}
            if overlap:
                raise DataFormatError(
                    f"fold {fold}: signers in both training and test data: {sorted(overlap)}"
                )
            dict_ex = dictionary_examples(dictionary, lab, test_signers | val_signers, citation)
            if log and citation is not None and dictionary is not None:
                kept = len(dictionary_examples(dictionary, lab, test_signers | val_signers))
                log(f"fold {fold}: {kept - len(dict_ex)} dictionary clips held out as citation")
            y_val = np.array([lab[items[i]["label"]] for i in val_idx], np.int64)

            def select(
                model: SignNet, val_idx: list[int] = val_idx, y_val: np.ndarray = y_val
            ) -> float:
                """Class-balanced mean log-probability of the true sign on the validation
                signers. With a few tokens per sign, top-5 there is mostly 0 or 1 per sign
                and saturates; the log-probability still separates the epochs."""
                probs = predict(model, corpus, val_idx, cfg.min_window, device=cfg.device)
                logp = np.log(np.clip(probs[np.arange(len(y_val)), y_val], 1e-12, None))
                return _class_mean(logp, y_val)

            train_ex += dict_ex
            for arm, backbone in backbones.items():
                run_dir = out / "runs" / f"{arm}-seed{seed}-fold{fold}"
                if (run_dir / "probs.npz").is_file():
                    run = read_json(run_dir / "run.json")
                    _check_fingerprint(run, prints[arm], run_dir)
                    # The citation store also decides which dictionary clips are trained on,
                    # so saved runs must have been made with the same one, or with none.
                    if run.get("citation_store") != cit_ref or (
                        cit_ref is not None and not (run_dir / "citation_probs.npz").is_file()
                    ):
                        raise ConfigError(
                            f"{run_dir}: saved run was made with another citation store, or "
                            "none; use a new output directory"
                        )
                    done.append(run)
                    continue
                if log:
                    log(
                        f"run {run_dir.name}: {len(train_ex)} training clips, {len(test_idx)} test clips"
                    )
                t0 = time.perf_counter()
                # Every arm trains once per candidate learning rate, with the same seed, and
                # keeps the model that scores best on the validation signers.
                rates = cfg.lr_candidates or (cfg.lr,)
                # Ties go to the earlier candidate (and, within a training, the later epoch).
                if len(rates) > 1 and not val_idx:
                    raise DataFormatError(
                        f"fold {fold}: no validation tokens to choose a learning rate with"
                    )
                best_fit: tuple[float, SignNet, int, float] | None = None
                lr_scores: dict[str, float | None] = {}
                for rate in rates:
                    if log and len(rates) > 1:
                        log(f"run {run_dir.name}: lr {rate:g}")
                    model, epoch, score = train_model(
                        train_ex,
                        len(vocabulary),
                        replace(cfg, lr=rate),
                        seed * 1000 + fold,
                        backbone,
                        log,
                        select if val_idx else None,
                    )
                    key = score if score is not None and math.isfinite(score) else -math.inf
                    lr_scores[f"{rate:g}"] = round(key, 4) if math.isfinite(key) else None
                    if best_fit is None or key > best_fit[0]:
                        best_fit = (key, model, epoch, rate)
                if best_fit is None:  # unreachable: rates is never empty
                    raise ConfigError("no learning rate to train with")
                best_score, model, epoch, chosen_lr = best_fit
                probs = predict(model, corpus, test_idx, cfg.min_window, device=cfg.device)
                y = np.array([lab[items[i]["label"]] for i in test_idx], np.int64)
                hits = topk_hits(probs, y)
                run = {
                    "schema": "finsl.cv-run/1",
                    "arm": arm,
                    "pretrained": backbone is not None,
                    "seed": seed,
                    "fold": fold,
                    "train_clips": len(train_ex),
                    "dictionary_clips": len(dict_ex),
                    "validation_signers": sorted(val_signers),
                    "validation_clips": len(val_idx),
                    "epoch": epoch,
                    "lr": chosen_lr,
                    # Class-balanced validation log-probability of the tested weights, and the
                    # best one each candidate rate reached (None: no validation or diverged).
                    "validation_score": round(best_score, 4)
                    if val_idx and math.isfinite(best_score)
                    else None,
                    "validation_scores_by_lr": lr_scores if val_idx else {},
                    "citation_store": cit_ref,
                    "test_clips": len(test_idx),
                    "top1": round(float(hits[1].mean()), 4),
                    "top5": round(float(hits[5].mean()), 4),
                    "seconds": round(time.perf_counter() - t0, 1),
                    "fingerprint": prints[arm],
                    "device": resolve_device(cfg.device).type,
                    "torch_version": torch.__version__,
                    "code_version": __version__,
                }
                if citation is not None:
                    c_probs = predict(model, citation, cit_idx, cfg.min_window, device=cfg.device)
                    c_y = np.array([lab[citation.items[i]["label"]] for i in cit_idx], np.int64)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        run_dir / "citation_probs.npz",
                        probs=c_probs.astype(np.float32),
                        labels=c_y,
                        items=np.array(cit_idx, np.int64),
                    )
                _save_run(run_dir, run, probs, y, np.array(test_idx, np.int64))
                done.append(run)
                if log:
                    log(f"run {run_dir.name}: top-1 {run['top1']:.3f}, top-5 {run['top5']:.3f}")
    return done


def _save_run(
    run_dir: Path, run: dict[str, Any], probs: np.ndarray, y: np.ndarray, idx: np.ndarray
) -> None:
    """``probs.npz`` marks a finished run, so it is renamed into place last."""
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_probs = run_dir / "probs.tmp.npz"
    np.savez_compressed(tmp_probs, probs=probs.astype(np.float32), labels=y, items=idx)
    write_json(run_dir / "run.json.tmp", run)
    os.replace(run_dir / "run.json.tmp", run_dir / "run.json")
    os.replace(tmp_probs, run_dir / "probs.npz")


def _citation_ref(store: Store) -> dict[str, Any]:
    """What a citation test result depends on: the store's content, not where it lives."""
    return {
        "store_json_sha256": sha256_file(store.root / "store.json"),
        "items": store.meta["items"],
    }


def _store_ref(store: Store) -> dict[str, Any]:
    return {
        "path": str(store.root),
        "store_json_sha256": sha256_file(store.root / "store.json"),
        "items": store.meta["items"],
    }


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for a, b in itertools.pairwise(edges):
        m = (conf > a) & (conf <= b)
        if m.any():
            err += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(err)


def _class_mean(hits: np.ndarray, y: np.ndarray) -> float:
    """Mean over the classes present in ``y`` of each class's hit rate."""
    return float(np.mean([hits[y == c].mean() for c in np.unique(y)]))


def _citation_scores(runs: list[tuple[np.ndarray, np.ndarray] | None], n: int) -> dict[str, Any]:
    """Class-balanced top-1 and top-5 on the held-out citation clips of the first ``n`` signs,
    the mean over runs. None unless every run tested them, so that arms are compared on the
    same runs."""
    none = {"citation_top1": None, "citation_top5": None, "citation_signs": 0, "citation_runs": 0}
    if not runs or any(r is None for r in runs):
        return none
    vals: dict[int, list[float]] = {1: [], 5: []}
    signs = 0
    for r in runs:
        assert r is not None
        probs, y = r
        m = y < n
        signs = len(np.unique(y[m]))
        if not m.any():
            return none
        hits = topk_hits(probs[m][:, :n], y[m])
        for k in (1, 5):
            vals[k].append(_class_mean(hits[k], y[m]))
    return {
        **{f"citation_top{k}": round(float(np.mean(v)), 4) for k, v in vals.items()},
        "citation_signs": signs,
        "citation_runs": len(runs),
    }


TOKEN_BINS = [(20, 29), (30, 49), (50, 99), (100, 199), (200, None)]


def _balanced_scores(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n: int
) -> dict[str, float]:
    """Class-balanced top-1/top-5 over the first ``n`` signs, pooled over folds, plain and
    with the training class frequency divided out (logit adjustment with tau 1, Menon et
    al. 2021). Each fold is (probs, labels, training token counts per sign)."""
    out: dict[str, list[np.ndarray]] = {"top1": [], "top5": [], "top1_adj": [], "top5_adj": []}
    ys = []
    for probs, y, counts in folds:
        m = y < n
        p = probs[m][:, :n]
        prior = np.maximum(counts[:n], 1) / np.maximum(counts[:n], 1).sum()
        for suffix, q in (("", p), ("_adj", p / prior)):
            hits = topk_hits(q, y[m])
            out["top1" + suffix].append(hits[1])
            out["top5" + suffix].append(hits[5])
        ys.append(y[m])
    y_all = np.concatenate(ys)
    return {k: _class_mean(np.concatenate(v), y_all) for k, v in out.items()}


def _averaged_rows(
    loaded: dict[tuple[str, int, int], dict[str, Any]],
    arms: list[str],
    seeds: list[int],
    sizes: list[int],
    train_counts: np.ndarray,
) -> list[dict[str, Any]] | None:
    """Scores of the models of ``arms`` x ``seeds`` with their probabilities averaged, per
    vocabulary size; None unless every one of them has a run for every fold."""
    folds = []
    for f in range(N_FOLDS):
        runs = [loaded.get((a, s, f)) for a in arms for s in seeds]
        if any(r is None for r in runs):
            return None
        first = runs[0]
        assert first is not None
        for r in runs:
            assert r is not None
            if not np.array_equal(r["items"], first["items"]):
                raise DataFormatError(f"fold {f}: runs were tested on different tokens")
        probs = np.mean([r["probs"] for r in runs if r is not None], axis=0)
        folds.append((probs, first["labels"], train_counts[f]))
    rows = []
    for n in sizes:
        sc = _balanced_scores(folds, n)
        rows.append(
            {
                "vocabulary_size": n,
                "models": len(arms) * len(seeds),
                **{
                    name: round(sc[key], 4)
                    for name, key in (
                        ("top1", "top1"),
                        ("top5", "top5"),
                        ("top1_adjusted", "top1_adj"),
                        ("top5_adjusted", "top5_adj"),
                    )
                },
            }
        )
    return rows


def summarise(
    corpus: Store,
    vocabulary: list[str],
    out: Path,
    *,
    seeds: list[int],
    step: int = 10,
    min_size: int = 30,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``finsl.cv-results/2`` document from the saved runs under ``out/runs``.

    An arm is complete when it has a run for every one of the ``N_FOLDS`` folds and every
    expected seed; the transfer check decides only on complete arms.
    """
    runs_dir = out / "runs"
    if not runs_dir.is_dir():
        raise InputMissingError(f"no runs under {runs_dir}")
    items = corpus.items
    n_vocab = len(vocabulary)
    vocab_sha = _digest(vocabulary)
    corpus_sha = sha256_file(corpus.root / "store.json")
    loaded: dict[tuple[str, int, int], dict[str, Any]] = {}
    for d in sorted(runs_dir.iterdir()):
        if not (d / "probs.npz").is_file():
            continue
        run = read_json(d / "run.json")
        fp = run.get("fingerprint") or {}
        if fp.get("vocabulary_sha256") != vocab_sha:
            raise ConfigError(f"{d}: run was trained on another vocabulary")
        if fp.get("corpus_store_sha256") != corpus_sha:
            raise ConfigError(f"{d}: run was trained on another corpus store")
        with np.load(d / "probs.npz") as z:
            probs, labels, idx = z["probs"], z["labels"], z["items"]
        if probs.ndim != 2 or probs.shape[1] != n_vocab or len(probs) != len(labels):
            raise DataFormatError(
                f"{d}: probabilities of shape {probs.shape} do not match {n_vocab} signs"
            )
        citation = None
        if (d / "citation_probs.npz").is_file():
            with np.load(d / "citation_probs.npz") as z:
                citation = (z["probs"], z["labels"])
        loaded[(run["arm"], run["seed"], run["fold"])] = {
            "run": run,
            "probs": probs,
            "labels": labels,
            "items": idx,
            "citation": citation,
        }
    if not loaded:
        raise InputMissingError(f"no finished runs under {runs_dir}")
    cit_refs = {
        json_text(v["run"].get("citation_store")) for k, v in loaded.items() if k[1] in seeds
    }
    if len(cit_refs) > 1:
        raise ConfigError(
            f"{runs_dir}: runs were made with different citation stores (or some with none)"
        )
    arms = sorted({k[0] for k in loaded})
    folds = list(range(N_FOLDS))
    sizes = list(range(min_size, n_vocab + 1, step))
    if not sizes or sizes[-1] != n_vocab:
        sizes.append(n_vocab)
    # Training tokens per sign: corpus tokens of the sign outside the test fold, averaged
    # over the folds; the bins describe how much data a sign had.
    lab = {s: i for i, s in enumerate(vocabulary)}
    per_fold = np.zeros((N_FOLDS, n_vocab), np.int64)
    for it in items:
        if it["label"] in lab and it.get("fold") is not None:
            per_fold[int(it["fold"]), lab[it["label"]]] += 1
    tokens_train = (per_fold.sum(0)[None, :] - per_fold).mean(0)

    # Frequency baseline: every token of a fold answered with the five signs most frequent
    # in that fold's training data, pooled over the folds. Under the class-balanced average
    # the same guess scores 5 / N, so only the token-weighted value is informative.
    prior_hits = np.zeros(len(sizes))
    prior_total = np.zeros(len(sizes))
    for f in folds:
        train_counts = per_fold.sum(0) - per_fold[f]
        for j, n in enumerate(sizes):
            top = np.argsort(-train_counts[:n], kind="stable")[:5]
            prior_hits[j] += per_fold[f, top].sum()
            prior_total[j] += per_fold[f, :n].sum()

    train_counts = per_fold.sum(0)[None, :] - per_fold  # (folds, signs)
    runs_out: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}
    averaged: dict[str, Any] = {}
    for arm in arms:
        pretrained = bool(next(v["run"]["pretrained"] for k, v in loaded.items() if k[0] == arm))
        missing = [f"seed{s}-fold{f}" for s in seeds for f in folds if (arm, s, f) not in loaded]
        ignored = sorted({k[1] for k in loaded if k[0] == arm} - set(seeds))
        complete = not missing
        arm_seeds = sorted({k[1] for k in loaded if k[0] == arm and k[1] in seeds})
        # Hits and test tokens per (vocabulary size, seed, k, sign), pooled over the folds,
        # so that every sign weighs the same however many folds its signers fall in.
        hits_pool = np.zeros((len(sizes), len(arm_seeds), 2, n_vocab))
        count_pool = np.zeros((len(sizes), len(arm_seeds), n_vocab))
        # Class-balanced top-k per fold (mean over seeds), only to show the spread.
        fold_vals: dict[int, dict[int, list[float]]] = {n: {1: [], 5: []} for n in sizes}
        fold_ids: dict[int, list[int]] = {n: [] for n in sizes}
        per_signer: dict[str, list[float]] = {}
        sign_hits = np.zeros(n_vocab)
        sign_count = np.zeros(n_vocab)
        eces = []
        for f in folds:
            per_seed: dict[int, dict[int, list[float]]] = {n: {1: [], 5: []} for n in sizes}
            for si, s in enumerate(arm_seeds):
                r = loaded.get((arm, s, f))
                if r is None:
                    continue
                probs, y = r["probs"], r["labels"]
                eces.append(_ece(probs, y))
                for j, n in enumerate(sizes):
                    m = y < n
                    if not m.any():
                        continue
                    hits = topk_hits(probs[m][:, :n], y[m])
                    for ki, k in enumerate((1, 5)):
                        np.add.at(hits_pool[j, si, ki], y[m], hits[k].astype(float))
                        per_seed[n][k].append(_class_mean(hits[k], y[m]))
                    np.add.at(count_pool[j, si], y[m], 1)
                full = topk_hits(probs, y)
                for i, h in zip(r["items"], full[5], strict=True):
                    per_signer.setdefault(items[int(i)]["signer_id"], []).append(float(h))
                np.add.at(sign_hits, y, full[5].astype(float))
                np.add.at(sign_count, y, 1)
            for n in sizes:
                if per_seed[n][5]:
                    fold_ids[n].append(f)
                    for k in (1, 5):
                        fold_vals[n][k].append(float(np.mean(per_seed[n][k])))
        for j, n in enumerate(sizes):
            if not fold_ids[n]:
                continue
            cnt = count_pool[j]  # (seeds, signs)
            seen = cnt.sum(0) > 0
            # A sign's rate per seed; NaN where that seed has no test token of the sign (a
            # missing run), so an incomplete arm is not scored as if it had failed them.
            with np.errstate(invalid="ignore", divide="ignore"):
                rate = {
                    k: np.where(cnt > 0, hits_pool[j, :, ki] / cnt, np.nan)[:, seen]
                    for ki, k in enumerate((1, 5))
                }
            micro = {
                k: hits_pool[j, :, ki].sum(1) / np.maximum(cnt.sum(1), 1)
                for ki, k in enumerate((1, 5))
            }
            runs_out.append(
                {
                    "arm": arm,
                    "vocabulary_size": n,
                    "pretrained": pretrained,
                    "tokens_per_sign_min": round(float(np.min(tokens_train[:n])), 1),
                    "signs_tested": int(seen.sum()),
                    "top5": round(float(np.nanmean(np.nanmean(rate[5], 1))), 4),
                    "top1": round(float(np.nanmean(np.nanmean(rate[1], 1))), 4),
                    "top5_micro": round(float(micro[5].mean()), 4),
                    "top1_micro": round(float(micro[1].mean()), 4),
                    "top5_prior_micro": round(float(prior_hits[j] / max(prior_total[j], 1)), 4),
                    # Only for complete rows, so that both arms are scored on the same runs.
                    **_citation_scores(
                        [v["citation"] for k, v in loaded.items() if k[0] == arm and k[1] in seeds]
                        if complete and len(fold_ids[n]) == N_FOLDS
                        else [],
                        n,
                    ),
                    "fold_ids": fold_ids[n],
                    "top5_folds": [round(x, 4) for x in fold_vals[n][5]],
                    "top1_folds": [round(x, 4) for x in fold_vals[n][1]],
                    "seeds": len(seeds),
                    "complete": complete and len(fold_ids[n]) == N_FOLDS,
                }
            )
        # The same models one at a time, with the class frequency divided out (mean over
        # seeds), next to the plain numbers above; only for complete arms.
        if complete:
            for row in (r for r in runs_out if r["arm"] == arm):
                seed_scores = [
                    _balanced_scores(
                        [
                            (
                                loaded[(arm, s, f)]["probs"],
                                loaded[(arm, s, f)]["labels"],
                                train_counts[f],
                            )
                            for f in folds
                        ],
                        row["vocabulary_size"],
                    )
                    for s in arm_seeds
                ]
                for k in (1, 5):
                    row[f"top{k}_adjusted"] = round(
                        float(np.mean([p[f"top{k}_adj"] for p in seed_scores])), 4
                    )
        averaged[arm] = _averaged_rows(loaded, [arm], arm_seeds, sizes, train_counts)
        by_tokens = []
        for lo, hi in TOKEN_BINS:
            m = (
                (tokens_train >= lo)
                & ((tokens_train < hi + 1) if hi is not None else True)
                & (sign_count > 0)
            )
            if m.any():
                by_tokens.append(
                    {
                        "tokens": f"{lo}-{hi}" if hi is not None else f"{lo}+",
                        "signs": int(m.sum()),
                        "top5": round(float(sign_hits[m].sum() / sign_count[m].sum()), 4),
                        "top5_mean_per_sign": round(
                            float((sign_hits[m] / sign_count[m]).mean()), 4
                        ),
                    }
                )
        detail[arm] = {
            "pretrained": pretrained,
            "complete": complete,
            "missing_runs": missing,
            "ignored_seeds": ignored,
            "per_signer_top5": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(per_signer.items())
            },
            "top5_by_tokens_per_sign": by_tokens,
            "calibration_error": round(float(np.mean(eces)), 4) if eces else None,
        }
    doc = {
        "schema": "finsl.cv-results/2",
        "protocol": {
            "folds": folds,
            "seeds": seeds,
            "split": "by signer; all tokens of a signer in one fold",
            "vocabulary": "first N candidates of the audit ranking; N in steps of "
            f"{step}; tested with the answers restricted to those N signs",
            "evaluation_span": "annotated token span, widened with context to min_window frames; "
            "for citation clips, which have no annotation, the sign as the live segmenter cuts "
            "it (see the citation store's span_rule)",
            "top5": "class-balanced: each sign's share of test tokens with the true sign in "
            "the top 5, pooled over all folds, averaged over the signs, then over seeds; the "
            "live test set signs every sign equally often",
            "top5_micro": "share of all test tokens, pooled over folds, mean over seeds",
            "top5_prior_micro": "token-weighted top-5 of guessing the five most frequent "
            "training signs for every token",
            "top5_folds": "class-balanced top-5 within each fold (mean over seeds), for spread",
            "citation_top5": "class-balanced top-5 on held-out dictionary citation clips "
            "(every dictionary source in the store), mean over the arm's runs, reported only "
            "when every run was tested on them; citation signs from rest are the condition of "
            "live use; given only for complete rows. No run trains on these clips or on another "
            "dictionary recording of the same sign by the same or an unknown signer, but "
            "citation signers may appear in the corpus training folds",
            "lr": "with lr_candidates, each run's learning rate is chosen per arm on the "
            "validation signers from the same candidates",
            "vocabulary_selection": "candidates ranked by token count over all corpus signers, "
            "test folds included: the sign set is chosen by frequency, never by accuracy",
            "by_tokens_per_sign": "top-5 over the whole trained vocabulary, not restricted to N",
            "top5_adjusted": "the same models with each sign's probability divided by its "
            "share of the fold's training tokens (logit adjustment, tau 1, fixed in advance: "
            "nothing is tuned on test folds), class-balanced, mean over seeds; complete arms only",
            "averaged": "one prediction per token from the probabilities of all seeds of an "
            "arm (all_arms: of every arm and seed) averaged, scored like top5 and "
            "top5_adjusted; only when every averaged model has every fold",
            "tokens_per_sign": "corpus tokens of the sign outside the test fold, mean over "
            "folds (validation signers included)",
        },
        "vocabulary": vocabulary,
        "corpus_store": _store_ref(corpus),
        "runs": runs_out,
        "arms": detail,
        "averaged": {
            **averaged,
            "all_arms": _averaged_rows(loaded, arms, seeds, sizes, train_counts)
            if len(arms) > 1
            else None,
        },
        "config": config or {},
        "code_version": __version__,
        "generated_at": utc_now(),
    }
    write_json(out / "cv-results.json", doc)
    return doc


def load_train_config(path: Path | None) -> TrainConfig:
    if path is None:
        return TrainConfig()
    import yaml

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return TrainConfig.from_dict(doc)
