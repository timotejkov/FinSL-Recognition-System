"""Scratch (A2, 15.12): a matching fit. The SignNet encoder learns an embedding in which clips of the same sign lie
close together, so a new clip can be named by its nearest dictionary example instead of a classifier head.

Same encoder, inputs, starting weights and augmentations as `finsl model fit`; a linear projection to `proj_dim`,
L2-normalised; InfoNCE in which each positive pair is normalised over the anchor's negatives only (other positives
of the anchor are left out of the denominator); a learned temperature (start 0.1, kept within 0.01-1). Each step
draws `signs_per_batch` signs uniformly and `clips_per_sign` clips of each, from different kinds of source (corpus,
dictionary, outside store) and different signers where the sign has them, so a sign's running-signing tokens and
its dictionary clips are positives of each other. Labels with fewer than 2 clips are left out. Optional: a source
classifier on the embedding through gradient reversal (`source_adversary` > 0).

Not package code yet: no tests, no fingerprint, no CV. Saves backbone.pt (finsl.backbone/1, plus the projection under
"proj") and match.json.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F_

from ..io_utils import sha256_file, utc_now, write_json
from .net import SignNet
from .store import Store
from .train import (
    TrainConfig,
    _GradReverse,
    _store_at,
    collate,
    dictionary_examples,
    load_backbone,
    resolve_device,
    train_view,
)

KINDS = ("corpus", "dictionary", "outside")


class _StepBatches(torch.utils.data.Dataset):
    """Batch k of the run, built from rng [seed, k]: independent of the number of workers."""

    def __init__(self, pools: list[dict[str, list[tuple[str, int, str]]]], cfg: TrainConfig, seed: int,
                 steps: int, signs_per_batch: int, clips_per_sign: int, own: list[bool] | None = None,
                 own_share: float | None = None) -> None:
        self.pools, self.cfg, self.seed, self.steps = pools, cfg, seed, steps
        self.spb, self.cps = signs_per_batch, clips_per_sign
        self.own_share = own_share
        self.own_idx = np.array([i for i, o in enumerate(own or []) if o]); self.out_idx = np.array([i for i, o in enumerate(own or []) if not o])

    def __len__(self) -> int:
        return self.steps

    def _pick(self, pool: dict[str, list[tuple[str, int, str]]], rng: np.random.Generator) -> list[tuple[str, int, int]]:
        # pool: kind -> [(store root, item, signer)]; cycle through the kinds, a new signer each time where possible
        kinds = [k for k in KINDS if pool.get(k)]
        rng.shuffle(kinds)
        used: set[tuple[str, str]] = set()
        out = []
        for j in range(self.cps):
            kind = kinds[j % len(kinds)]
            cands = pool[kind]
            fresh = [c for c in cands if (kind, c[2]) not in used]
            root, item, signer = (fresh or cands)[int(rng.integers(len(fresh or cands)))]
            used.add((kind, signer))
            out.append((root, item, KINDS.index(kind)))
        return out

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, k, 3])
        if self.own_share is None:
            signs = rng.choice(len(self.pools), self.spb, replace=False)
        else:  # a fixed share of each batch from the own (non-outside) labels, the rest from the outside stores
            k = int(round(self.spb * self.own_share))
            signs = np.concatenate([rng.choice(self.own_idx, k, replace=False), rng.choice(self.out_idx, self.spb - k, replace=False)])
        clips, labels, kinds = [], [], []
        for s in signs:
            for root, item, kind in self._pick(self.pools[s], rng):
                clips.append(train_view(_store_at(root), item, self.cfg, rng))
                labels.append(int(s)); kinds.append(kind)
        x, mask = collate(clips)
        return x, mask, torch.tensor(labels), torch.tensor(kinds)


def info_nce(z: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Mean over (anchor, positive) pairs of -log exp(s_ap) / (exp(s_ap) + sum over the anchor's negatives)."""
    s = z @ z.T * scale
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    pos = same & ~eye
    neg = ~same
    neg_lse = torch.logsumexp(s.masked_fill(~neg, float("-inf")), dim=1, keepdim=True)  # (B, 1)
    pair = s - torch.logaddexp(s, neg_lse.expand_as(s))  # log of the normalised positive
    return -(pair[pos]).mean()


def match_fit(
    corpus: Store,
    vocabulary: list[str],
    cfg: TrainConfig,
    out: Path,
    seed: int = 0,
    backbone: Path | None = None,
    dictionary: Store | None = None,
    aux_stores: list[Store] | None = None,
    steps: int = 12000,
    signs_per_batch: int = 32,
    clips_per_sign: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    warmup: int = 1000,
    proj_dim: int = 128,
    temperature: float = 0.1,
    source_adversary: float = 0.0,
    own_share: float | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log = log or (lambda s: None)
    torch.manual_seed(seed)
    lab = {s: i for i, s in enumerate(vocabulary)}
    pools: dict[str, dict[str, list[tuple[str, int, str]]]] = defaultdict(lambda: defaultdict(list))
    for i, it in enumerate(corpus.items):
        if it["label"] in lab and it.get("fold") is not None:
            pools[it["label"]]["corpus"].append((str(corpus.root), i, str(it.get("signer_id"))))
    for ex in dictionary_examples(dictionary, lab, set()):
        it = ex.store.items[ex.index]
        pools[it["label"]]["dictionary"].append((str(ex.store.root), ex.index, str(it.get("signer_id"))))
    for k, st in enumerate(aux_stores or []):
        if st.meta["layout"] != corpus.meta["layout"]:
            raise ValueError(f"{st.root}: not of the corpus store's layout")
        for i, it in enumerate(st.items):
            pools[f"aux{k}:{it['label']}"]["outside"].append((str(st.root), i, str(it.get("signer_id"))))
    names = sorted(n for n, p in pools.items() if sum(len(v) for v in p.values()) >= 2)
    dropped = len(pools) - len(names)
    plist = [dict(pools[n]) for n in names]
    counts = {k: sum(len(p.get(k, [])) for p in plist) for k in KINDS}
    log(f"match-fit: {len(names)} labels ({dropped} with < 2 clips left out), clips {counts}")

    dev = resolve_device(cfg.device)
    net = SignNet(1, cfg.net)
    if backbone is not None:
        net.load_backbone(load_backbone(backbone, cfg, corpus))
    proj = torch.nn.Linear(cfg.net.dim, proj_dim)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
    src_head = torch.nn.Linear(cfg.net.dim, len(KINDS)) if source_adversary > 0 else None
    mods = [net, proj] + ([src_head] if src_head is not None else [])
    for m in mods:
        m.to(dev)
    log_scale.data = log_scale.data.to(dev)
    params = [p for m in mods for p in m.parameters() if p.requires_grad] + [log_scale]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    own = [not n.startswith("aux") for n in names]
    one_dict = sum(1 for n, p in zip(names, plist) if not n.startswith("aux") and len(p.get("dictionary", [])) == 1)
    log(f"match-fit: own labels {sum(own)}, of them with exactly one dictionary clip {one_dict}; own share {own_share}")
    ds = _StepBatches(plist, cfg, seed, steps, signs_per_batch, clips_per_sign, own, own_share)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=cfg.workers,
                                         persistent_workers=cfg.workers > 0, prefetch_factor=4 if cfg.workers else None)
    t0 = time.time(); run_loss = []; history = []
    for m in mods:
        m.train()
    for step, (x, mask, y, kind) in enumerate(loader):
        a = (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr * a
        x, mask, y, kind = x.to(dev), mask.to(dev), y.to(dev), kind.to(dev)
        e = net.embed_clip(x, mask)
        z = F_.normalize(proj(e), dim=1)
        with torch.no_grad():
            log_scale.clamp_(0.0, math.log(100.0))  # temperature within 0.01-1
        loss = info_nce(z, y, log_scale.exp())
        if src_head is not None:
            loss = loss + F_.cross_entropy(src_head(_GradReverse.apply(e, source_adversary)), kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        run_loss.append(float(loss))
        if (step + 1) % 200 == 0 or step + 1 == steps:
            msg = f"step {step + 1}/{steps} loss {np.mean(run_loss):.4f} temperature {math.exp(-float(log_scale)):.4f} ({time.time() - t0:.0f} s, {dev.type})"
            log(msg); history.append(msg); run_loss = []
    out.mkdir(parents=True, exist_ok=True)
    net.cpu(); proj.cpu()
    torch.save({"schema": "finsl.backbone/1", "net": cfg.net.to_dict(), "layout": corpus.meta["layout"], "fps": corpus.meta["fps"],
                "state": net.backbone_state(), "proj": proj.state_dict(), "temperature": math.exp(-float(log_scale.cpu()))},
               out / "backbone.pt")
    report = {"schema": "finsl.match-fit/0-scratch", "labels": len(names), "labels_left_out": dropped, "clips": counts,
              "steps": steps, "signs_per_batch": signs_per_batch, "clips_per_sign": clips_per_sign, "lr": lr,
              "weight_decay": weight_decay, "warmup": warmup, "proj_dim": proj_dim, "temperature_start": temperature,
              "temperature_end": math.exp(-float(log_scale.cpu())), "source_adversary": source_adversary, "own_share": own_share, "own_labels": sum(own),
              "own_labels_one_dictionary_clip": one_dict, "seed": seed,
              "backbone_init": str(backbone) if backbone else None, "config": cfg.to_dict(), "device": dev.type,
              "torch_version": torch.__version__, "seconds": round(time.time() - t0), "history": history,
              "backbone_sha256": sha256_file(out / "backbone.pt"), "generated_at": utc_now()}
    write_json(out / "match.json", report)
    return report
