"""Training, pretraining and signer-independent cross-validation (FR-TRN-01, FR-TRN-02).

* :func:`pretrain` trains the network on a pretraining store (ASL) and saves its backbone.
* :func:`cross_validate` runs PRD 11.2 step 2: for each of the 5 signer folds it trains on
  the other folds (plus dictionary clips, which are training-only) and tests on the held-out
  signers, once from random initialisation and once from the pretrained backbone, for each
  seed. No setting is chosen on a test fold: the schedule is fixed in the configuration.
* :func:`summarise` turns the saved per-run predictions into the ``finsl.cv-results/1``
  document read by ``finsl check transfer``: top-5 against vocabulary size (the first N
  candidates of the token-count ranking, in steps of 10, decided with the vocabulary
  restriction of FR-ISR-04) and against tokens per sign, with and without pretraining.

Everything that decides a result (configuration, store hashes, code version, seeds) is
written next to it, so a run can be repeated from a tagged commit (FR-TRN-01).
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .. import __version__
from ..errors import ConfigError, DataFormatError, InputMissingError
from ..io_utils import read_json, sha256_file, utc_now, write_json
from . import features as F
from .net import NetConfig, SignNet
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
    # Augmentation (training only).
    boundary_jitter: float = 0.15  # share of the span the start and end may move inwards
    speed: tuple[float, float] = (0.8, 1.25)
    scale: tuple[float, float] = (0.9, 1.1)
    rotate_deg: float = 10.0
    shift: float = 0.1
    frame_drop: float = 0.1
    hand_drop: float = 0.05
    threads: int = 0  # 0: leave torch's default
    device: str = "auto"  # auto: CUDA, then Apple MPS, then CPU
    workers: int = 0  # processes preparing batches; 0: in the training process
    net: NetConfig = field(default_factory=NetConfig)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        d = dict(d)
        net = NetConfig(**d.pop("net", {}))
        known = set(cls.__dataclass_fields__) - {"net"}
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"unknown training settings: {sorted(unknown)}")
        for k in ("speed", "scale"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(net=net, **d)

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "net"}
        out["speed"], out["scale"] = list(self.speed), list(self.scale)
        out["net"] = self.net.to_dict()
        return out


# ------------------------------------------------------------------------- batching


def _fit_length(clip: np.ndarray, max_len: int) -> np.ndarray:
    """Clips longer than the model's window are subsampled evenly to ``max_len`` frames."""
    if len(clip) <= max_len:
        return clip
    idx = np.round(np.linspace(0, len(clip) - 1, max_len)).astype(np.int64)
    return clip[idx]


def eval_view(store: Store, i: int, max_len: int) -> np.ndarray:
    """The annotated span of a clip, as seen at test time."""
    s0, s1 = store.items[i]["span"]
    return _fit_length(store.clip(i)[s0:s1], max_len)


def train_view(store: Store, i: int, cfg: TrainConfig, rng: np.random.Generator) -> np.ndarray:
    """A randomly perturbed view of a clip: boundaries, speed, geometry, dropped points."""
    clip = store.clip(i)
    s0, s1 = store.items[i]["span"]
    n = s1 - s0
    j = int(math.floor(cfg.boundary_jitter * n))
    # Start and end move inwards by up to the jitter share of the span, or outwards into
    # the stored context by up to half a span, so the context never dominates the clip.
    ctx = n // 2
    lo = int(rng.integers(max(0, s0 - ctx), s0 + j + 1))
    hi_lo = max(lo + 1, s1 - j)
    hi_hi = max(hi_lo, min(len(clip), s1 + ctx))
    hi = int(rng.integers(hi_lo, hi_hi + 1))
    clip = clip[lo:hi]
    speed = rng.uniform(*cfg.speed)
    m = max(1, int(round(len(clip) / speed)))
    clip = clip[np.minimum((np.arange(m) * speed).astype(np.int64), len(clip) - 1)]
    if cfg.frame_drop > 0 and len(clip) > 4:
        keep = rng.random(len(clip)) >= cfg.frame_drop
        if keep.sum() >= 2:
            clip = clip[keep]
    clip = clip.copy()
    a = math.radians(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    s = rng.uniform(*cfg.scale)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32) * s
    clip = clip @ rot.T + rng.uniform(-cfg.shift, cfg.shift, size=2).astype(np.float32)
    if cfg.hand_drop > 0:
        for part in ("right_hand", "left_hand"):
            drop = rng.random(len(clip)) < cfg.hand_drop
            clip[drop, F.SLICES[part]] = np.nan
    return _fit_length(clip.astype(np.float32), cfg.net.max_len)


def collate(clips: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    t = max(len(c) for c in clips)
    x = np.full((len(clips), t, F.N_POINTS, 2), np.nan, np.float32)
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


class _Batches(torch.utils.data.Dataset):
    """Every training batch of a run, epoch after epoch, as one sequence.

    Shuffling and augmentation are seeded per (run, epoch, batch), so results do not depend
    on the number of worker processes, and one loader serves the whole run: worker processes
    start once rather than once per epoch.
    """

    def __init__(
        self, refs: list[tuple[str, int]], labels: np.ndarray, cfg: TrainConfig, seed: int
    ) -> None:
        self.refs, self.labels, self.cfg, self.seed = refs, labels, cfg, seed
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
            train_view(_store_at(self.refs[i][0]), self.refs[i][1], self.cfg, rng) for i in idx
        ]
        x, mask = collate(clips)
        return x, mask, torch.from_numpy(self.labels[idx]).long()


def train_model(
    examples: list[Example],
    n_classes: int,
    cfg: TrainConfig,
    seed: int,
    init_backbone: dict[str, torch.Tensor] | None = None,
    log: Callable[[str], None] | None = None,
) -> SignNet:
    if not examples:
        raise DataFormatError("no training examples")
    torch.manual_seed(seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)
    model = SignNet(n_classes, cfg.net)
    if init_backbone is not None:
        model.load_backbone(init_backbone)
    model.to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and n != "pos"]
    other = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and n != "pos")]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": other, "weight_decay": 0}],
        lr=cfg.lr,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    steps_per_epoch = max(1, len(examples) // cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    warmup = steps_per_epoch * cfg.warmup_epochs
    labels = np.array([e.label for e in examples])
    refs = []
    for e in examples:
        _OPEN_STORES.setdefault(str(e.store.root), e.store)
        refs.append((str(e.store.root), e.index))
    data = _Batches(refs, labels, cfg, seed)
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
    for k, (x, mask, y) in enumerate(loader):
        for g in opt.param_groups:
            g["lr"] = _lr_at(k, total, warmup, cfg.lr)
        loss = loss_fn(model(x.to(device), mask.to(device)), y.to(device))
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
    return model.cpu()


@torch.no_grad()
def predict(
    model: SignNet, store: Store, indices: list[int], batch: int = 256, device: str = "auto"
) -> np.ndarray:
    """Class probabilities (n, classes) for clips evaluated on their annotated span."""
    dev = resolve_device(device)
    model.eval().to(dev)
    out = []
    for b in range(0, len(indices), batch):
        x, mask = collate([eval_view(store, i, model.cfg.max_len) for i in indices[b : b + batch]])
        out.append(torch.softmax(model(x.to(dev), mask.to(dev)), dim=-1).float().cpu().numpy())
    model.cpu()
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
    labels = sorted({it["label"] for it in store.items})
    lab = {k: i for i, k in enumerate(labels)}
    signers = sorted({it["signer_id"] for it in store.items})
    held = set(np.random.default_rng(seed).choice(signers, holdout_signers, replace=False))
    train_ex = [
        Example(store, i, lab[it["label"]])
        for i, it in enumerate(store.items)
        if it["signer_id"] not in held
    ]
    test_idx = [i for i, it in enumerate(store.items) if it["signer_id"] in held]
    model = train_model(train_ex, len(labels), cfg, seed, log=log)
    probs = predict(model, store, test_idx, device=cfg.device)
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
    if doc["net"] != cfg.net.to_dict():
        raise ConfigError(f"{path}: network settings differ from the configuration's")
    if doc["layout"] != store.meta["layout"] or float(doc["fps"]) != float(store.meta["fps"]):
        raise DataFormatError(f"{path}: feature layout or frame rate differs from the store's")
    state: dict[str, torch.Tensor] = doc["state"]
    return state


# ------------------------------------------------------------------ cross-validation


def topk_hits(
    probs: np.ndarray, y: np.ndarray, ks: tuple[int, ...] = (1, 5)
) -> dict[int, np.ndarray]:
    order = np.argsort(-probs, axis=1)
    return {k: (order[:, :k] == y[:, None]).any(axis=1) for k in ks}


def vocabulary_from_audit(audit: dict[str, Any]) -> list[str]:
    """Candidate sign IDs in ranking order (PRD 8.4); the ranking is fixed before testing."""
    cands = sorted(audit.get("candidates") or [], key=lambda c: c["rank"])
    ids = [c["sign_id"] for c in cands if c.get("sign_id")]
    if len(ids) != len(cands):
        raise DataFormatError("audit lists candidates without a Signbank ID")
    return ids


def cross_validate(
    corpus: Store,
    vocabulary: list[str],
    cfg: TrainConfig,
    out: Path,
    *,
    seeds: list[int],
    arms: dict[str, Path | None],
    dictionary: Store | None = None,
    folds: list[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Train and test one model per (arm, seed, fold); save probabilities per run.

    ``arms`` maps an arm name to a backbone file, or None for random initialisation.
    Finished runs (``probs.npz`` present) are skipped, so an interrupted job can resume.
    """
    lab = {s: i for i, s in enumerate(vocabulary)}
    items = corpus.items
    in_vocab = [
        i for i, it in enumerate(items) if it["label"] in lab and it.get("fold") is not None
    ]
    dict_ex = (
        [
            Example(dictionary, i, lab[it["label"]])
            for i, it in enumerate(dictionary.items)
            if it["label"] in lab
        ]
        if dictionary is not None
        else []
    )
    backbones = {a: (load_backbone(p, cfg, corpus) if p else None) for a, p in arms.items()}
    done = []
    for seed in seeds:
        for fold in folds if folds is not None else range(N_FOLDS):
            test_idx = [i for i in in_vocab if items[i]["fold"] == fold]
            train_ex = [
                Example(corpus, i, lab[items[i]["label"]])
                for i in in_vocab
                if items[i]["fold"] != fold
            ]
            train_ex += dict_ex
            for arm, backbone in backbones.items():
                run_dir = out / "runs" / f"{arm}-seed{seed}-fold{fold}"
                if (run_dir / "probs.npz").is_file():
                    done.append(read_json(run_dir / "run.json"))
                    continue
                if log:
                    log(
                        f"run {run_dir.name}: {len(train_ex)} training clips, {len(test_idx)} test clips"
                    )
                t0 = time.perf_counter()
                model = train_model(
                    train_ex, len(vocabulary), cfg, seed * 1000 + fold, backbone, log
                )
                probs = predict(model, corpus, test_idx, device=cfg.device)
                run_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    run_dir / "probs.npz",
                    probs=probs.astype(np.float32),
                    labels=np.array([lab[items[i]["label"]] for i in test_idx], np.int64),
                    items=np.array(test_idx, np.int64),
                )
                y = np.array([lab[items[i]["label"]] for i in test_idx])
                hits = topk_hits(probs, y)
                run = {
                    "schema": "finsl.cv-run/1",
                    "arm": arm,
                    "pretrained": backbone is not None,
                    "seed": seed,
                    "fold": fold,
                    "train_clips": len(train_ex),
                    "dictionary_clips": len(dict_ex),
                    "test_clips": len(test_idx),
                    "top1": round(float(hits[1].mean()), 4),
                    "top5": round(float(hits[5].mean()), 4),
                    "seconds": round(time.perf_counter() - t0, 1),
                }
                write_json(run_dir / "run.json", run)
                done.append(run)
                if log:
                    log(f"run {run_dir.name}: top-1 {run['top1']:.3f}, top-5 {run['top5']:.3f}")
    return done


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


TOKEN_BINS = [(20, 29), (30, 49), (50, 99), (100, 199), (200, None)]


def summarise(
    corpus: Store,
    vocabulary: list[str],
    out: Path,
    *,
    step: int = 10,
    min_size: int = 30,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``finsl.cv-results/1`` document from the saved runs under ``out/runs``."""
    runs_dir = out / "runs"
    if not runs_dir.is_dir():
        raise InputMissingError(f"no runs under {runs_dir}")
    items = corpus.items
    loaded: dict[tuple[str, int, int], dict[str, Any]] = {}
    for d in sorted(runs_dir.iterdir()):
        if (d / "probs.npz").is_file():
            run = read_json(d / "run.json")
            with np.load(d / "probs.npz") as z:
                loaded[(run["arm"], run["seed"], run["fold"])] = {
                    "run": run,
                    "probs": z["probs"],
                    "labels": z["labels"],
                    "items": z["items"],
                }
    if not loaded:
        raise InputMissingError(f"no finished runs under {runs_dir}")
    arms = sorted({k[0] for k in loaded})
    seeds = sorted({k[1] for k in loaded})
    folds = sorted({k[2] for k in loaded})
    n_vocab = len(vocabulary)
    sizes = list(range(min_size, n_vocab + 1, step))
    if not sizes or sizes[-1] != n_vocab:
        sizes.append(n_vocab)
    # Training tokens per sign: corpus tokens of the sign outside the test fold, averaged
    # over folds; the bins describe how much data a sign had.
    tokens_total = np.zeros(n_vocab, np.int64)
    lab = {s: i for i, s in enumerate(vocabulary)}
    for it in items:
        if it["label"] in lab and it.get("fold") is not None:
            tokens_total[lab[it["label"]]] += 1

    runs_out: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}
    for arm in arms:
        pretrained = bool(next(v["run"]["pretrained"] for k, v in loaded.items() if k[0] == arm))
        complete = all((arm, s, f) in loaded for s in seeds for f in folds)
        per_size: dict[int, list[float]] = {n: [] for n in sizes}
        top1_size: dict[int, list[float]] = {n: [] for n in sizes}
        per_signer: dict[str, list[float]] = {}
        sign_hits = np.zeros(n_vocab)
        sign_count = np.zeros(n_vocab)
        eces = []
        for f in folds:
            fold_top5: dict[int, list[float]] = {n: [] for n in sizes}
            fold_top1: dict[int, list[float]] = {n: [] for n in sizes}
            for s in seeds:
                r = loaded.get((arm, s, f))
                if r is None:
                    continue
                probs, y = r["probs"], r["labels"]
                eces.append(_ece(probs, y))
                for n in sizes:
                    m = y < n
                    if not m.any():
                        continue
                    hits = topk_hits(probs[m][:, :n], y[m])
                    fold_top5[n].append(float(hits[5].mean()))
                    fold_top1[n].append(float(hits[1].mean()))
                full = topk_hits(probs, y)
                for i, h in zip(r["items"], full[5], strict=True):
                    per_signer.setdefault(items[int(i)]["signer_id"], []).append(float(h))
                np.add.at(sign_hits, y, full[5].astype(float))
                np.add.at(sign_count, y, 1)
            for n in sizes:
                if fold_top5[n]:
                    per_size[n].append(float(np.mean(fold_top5[n])))
                    top1_size[n].append(float(np.mean(fold_top1[n])))
        for n in sizes:
            if len(per_size[n]) == len(folds):
                runs_out.append(
                    {
                        "arm": arm,
                        "vocabulary_size": n,
                        "pretrained": pretrained,
                        "tokens_per_sign_min": int(np.min(tokens_total[:n])),
                        "top5_folds": [round(v, 4) for v in per_size[n]],
                        "top1_folds": [round(v, 4) for v in top1_size[n]],
                        "seeds": len(seeds),
                        "complete": complete,
                    }
                )
        by_tokens = []
        for lo, hi in TOKEN_BINS:
            m = (
                (tokens_total >= lo)
                & ((tokens_total <= hi) if hi is not None else True)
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
            "per_signer_top5": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(per_signer.items())
            },
            "top5_by_tokens_per_sign": by_tokens,
            "calibration_error": round(float(np.mean(eces)), 4) if eces else None,
        }
    doc = {
        "schema": "finsl.cv-results/1",
        "protocol": {
            "folds": folds,
            "seeds": seeds,
            "split": "by signer; all tokens of a signer in one fold (PRD 8.6)",
            "vocabulary": "first N candidates of the audit ranking; N in steps of "
            f"{step}; tested with the vocabulary restriction of FR-ISR-04",
            "evaluation_span": "annotated token span",
            "fold_value": "mean over seeds of the share of test tokens with the true sign in the top 5",
        },
        "vocabulary": vocabulary,
        "corpus_store": _store_ref(corpus),
        "runs": runs_out,
        "arms": detail,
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


def json_dump(doc: Any) -> str:
    return json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2)
