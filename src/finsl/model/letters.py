"""Fingerspelled letters: samples, classifier and its check on unseen people.

The corpus holds a few hundred fingerspelled letters, and some letters not at all, so the
alphabet is learned from letter samples recorded for the purpose (the capture mode of
``finsl demo``). A capture session is a folder like a test recording:

=================  =========================================================================
``session.json``   ``purpose`` (:data:`PURPOSE`), the person's code as ``signer``, ``hand``
``events.jsonl``   ``prompt`` (``n``, ``letter``, ``t``) and ``key`` (``key``, ``n``, ``t``)
``stream.npz``     the landmarks of every frame (``t_ms``, ``points``)
=================  =========================================================================

A sample is the stream from a prompt to the key that says the letter was made
(:data:`DONE`); any other key ends the prompt without a sample. In use a letter reaches the
classifier as the sign finder cuts it from the stream, with the hand coming up and going
down again, so each sample is cut by the same tagger and that cut is what the classifier
is trained on (the ``span`` of a store item).

The classifier sees the signing hand only: its 21 points around the wrist, in shoulder
widths, and where the wrist is, because Å, Ä and Ö are A and O with a movement. It is a
small version of the sign network (:class:`~finsl.model.net.ConvBlock`). The baseline it is
compared with looks at each frame alone and averages.

Letter samples are personal data of the people who gave them, like every store.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..errors import ConfigError, DataFormatError, InputMissingError
from ..io_utils import sha256_file, write_json
from . import features
from .net import ConvBlock
from .store import LAYOUT, Store, StoreWriter
from .tagger import Tagger

ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZÅÄÖ")
PURPOSE = "letter-samples"
DONE = "done"
LETTER_SCHEMA = "finsl.letter-model/1"
SOURCE_KIND = "letters"
# A hand is about a third of a shoulder width long: scaled so that its points are of the
# size of the wrist position they are given with.
HAND_SCALE = 3.0
N_VIEW = features.N_HAND + 1  # the hand around its wrist, and the wrist
MIN_HAND_SHARE = 0.5
HELD_OVER_MS = 1000
THRESHOLDS = (0.3, 0.5, 0.7)


@dataclass(frozen=True)
class LetterConfig:
    dim: int = 96
    blocks: int = 2
    kernel: int = 5
    dropout: float = 0.2
    max_len: int = 48
    # False is the per-frame baseline: no movement in the input and no look at neighbours.
    sequence: bool = True
    epochs: int = 60
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def session_samples(folder: Path) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
    """The header of a capture session and its samples as (letter, from ms, until ms)."""
    header_p = folder / "session.json"
    if not header_p.is_file() or not (folder / "events.jsonl").is_file():
        raise InputMissingError(f"no letter samples at {folder}")
    header = json.loads(header_p.read_text(encoding="utf-8"))
    if header.get("purpose") != PURPOSE:
        # A test recording must never reach training: its signers are who the model is
        # tested on, and they agreed to testing only.
        raise DataFormatError(
            f"{folder}: purpose {header.get('purpose')!r}, not {PURPOSE!r}: "
            "only letter samples are trained on"
        )
    if not header.get("signer") or header.get("hand") not in ("right", "left"):
        raise DataFormatError(f"{header_p}: needs the person's code and hand (right or left)")
    samples = []
    shown: dict[str, Any] | None = None
    with open(folder / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if e["event"] == "prompt":
                if e["letter"] not in ALPHABET:
                    raise DataFormatError(f"{folder}: {e['letter']!r} is not a letter")
                shown = e
            elif e["event"] == "key" and shown is not None and e["n"] == shown["n"]:
                if e["key"] == DONE and e["t"] > shown["t"]:
                    samples.append((shown["letter"], int(shown["t"]), int(e["t"])))
                shown = None
    return header, samples


def build_letter_store(
    sessions: list[Path],
    tagger: Tagger,
    out: Path,
    *,
    tagger_sha256: str,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Letter samples of capture sessions as a feature store. An item is one sample, whole,
    with the letter as the tagger cuts it as ``span``: the last cut of the sample, in the
    tagger's mode for signs made one at a time. Of a cut that begins with the sample, the
    person had not lowered the hand after the letter before, only the last
    :data:`HELD_OVER_MS` are taken, and such samples are counted (``held_over``). A sample
    without a cut, or with the person's signing hand found in under half of the cut, is
    left out and counted."""
    if not sessions:
        raise ConfigError("no capture sessions given")
    writer = StoreWriter(out, tagger.fps)
    counts: Counter[str] = Counter()
    letters: Counter[str] = Counter()
    used = []
    try:
        for folder in sessions:
            header, samples = session_samples(folder)
            if not (folder / "stream.npz").is_file():
                raise InputMissingError(f"{folder}: no stream.npz")
            with np.load(folder / "stream.npz") as doc:
                t_ms, points = doc["t_ms"], doc["points"]
            if points.shape[1:] != (features.N_POINTS, 2):
                raise DataFormatError(f"{folder / 'stream.npz'}: not stored points")
            hand = features.SLICES[f"{header['hand']}_hand"].start
            kept = 0
            for letter, t0, t1 in samples:
                counts["samples"] += 1
                of = (t_ms >= t0) & (t_ms < t1)
                clip = features.resample(points[of], t_ms[of], tagger.fps)
                cuts = tagger.segments(clip, single=True) if len(clip) else []
                if not cuts:
                    counts["no_cut"] += 1
                    continue
                # The key is pressed while the letter is held: the letter is the last cut.
                s0, s1 = cuts[-1]
                if s0 == 0:
                    # The hand was up when the letter appeared, so the cut begins with
                    # the letter before: only its end is this letter.
                    s0 = max(0, s1 - round(HELD_OVER_MS * tagger.fps / 1000))
                    counts["held_over"] += 1
                if np.isfinite(clip[s0:s1, hand, 0]).mean() < MIN_HAND_SHARE:
                    counts["no_hand"] += 1
                    continue
                writer.add(
                    clip,
                    {
                        "label": f"letter:{letter}",
                        "letter": letter,
                        "signer": header["signer"],
                        "session": folder.name,
                        "hands": header["hand"],
                        "span": [int(s0), int(s1)],
                        "source": PURPOSE,
                    },
                )
                counts["kept"] += 1
                letters[letter] += 1
                kept += 1
            used.append(
                {
                    "session": folder.name,
                    "signer": header["signer"],
                    "events_sha256": sha256_file(folder / "events.jsonl"),
                    "kept": kept,
                }
            )
            if progress:
                progress(f"{folder.name}: {kept} of {len(samples)} samples")
    except BaseException:
        writer.abort()
        raise
    return writer.close(
        {
            "source_kind": SOURCE_KIND,
            "sessions": used,
            "tagger_sha256": tagger_sha256,
            "report": {
                **{k: counts[k] for k in ("samples", "kept", "no_cut", "no_hand", "held_over")},
                "per_letter": {a: letters[a] for a in ALPHABET},
            },
        }
    )


def hand_view(clip: np.ndarray, span: tuple[int, int], left: bool) -> np.ndarray | None:
    """What the letter classifier sees of the frames ``span`` of stored points: (T, N_VIEW,
    2), the signing hand around its wrist and then the wrist itself, in shoulder widths
    from the shoulder midpoint, a left hand mirrored to a right one. NaN where the hand was
    not found. None without shoulders, or with the hand in under half of the frames."""
    norm = features.normalise(clip[span[0] : span[1]])
    if norm is None or len(norm) == 0:
        return None
    if left:
        norm = features.mirror(norm)
    hand = norm[:, features.SLICES["right_hand"]]
    if np.isfinite(hand[:, 0, 0]).mean() < MIN_HAND_SHARE:
        return None
    wrist = hand[:, :1]
    return np.concatenate([(hand - wrist) * HAND_SCALE, wrist], axis=1).astype(np.float32)


def fitted(view: np.ndarray, max_len: int) -> np.ndarray:
    """A view of at most ``max_len`` frames: a longer one keeps frames evenly over its
    whole length, because the movement of a letter is in all of it."""
    if len(view) <= max_len:
        return view
    return view[np.round(np.linspace(0, len(view) - 1, max_len)).astype(int)]


def varied(view: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A training view as another person or camera might have given it: ends cut a little
    differently, faster or slower, the hand turned, larger or smaller, held elsewhere."""
    n = len(view)
    a = int(rng.uniform(0, 0.15) * n)
    b = n - int(rng.uniform(0, 0.15) * n)
    length = max(2, round((b - a) * rng.uniform(0.8, 1.25)))
    out = view[np.round(np.linspace(a, max(a, b - 1), length)).astype(int)].copy()
    angle = rng.uniform(-0.26, 0.26)  # 15 degrees either way
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, s], [-s, c]], np.float32)
    stretch = rng.uniform(0.85, 1.15, 2).astype(np.float32)
    out[:, :-1] = (out[:, :-1] @ turn) * stretch
    out[:, -1] = out[:, -1] * rng.uniform(0.9, 1.1) + rng.normal(0, 0.1, 2).astype(np.float32)
    return out


def frame_inputs(x: torch.Tensor, sequence: bool) -> torch.Tensor:
    """(B, T, N_VIEW, 2) with NaN for a missing hand -> (B, T, 4 * N_VIEW + 1): the points,
    how each moved since the frame before (zero for the baseline) and whether the hand
    was found."""
    present = torch.isfinite(x[..., 0, 0])
    xz = torch.nan_to_num(x, nan=0.0)
    moved = torch.zeros_like(xz)
    if sequence:
        both = (present[:, 1:] & present[:, :-1])[..., None, None]
        moved[:, 1:] = (xz[:, 1:] - xz[:, :-1]) * both
    b, t = x.shape[:2]
    return torch.cat(
        [xz.reshape(b, t, -1), moved.reshape(b, t, -1), present.float().unsqueeze(-1)], dim=-1
    )


class LetterNet(nn.Module):
    def __init__(self, n_classes: int, cfg: LetterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Sequential(
            nn.Linear(4 * N_VIEW + 1, cfg.dim * 2),
            nn.LayerNorm(cfg.dim * 2),
            nn.SiLU(),
            nn.Linear(cfg.dim * 2, cfg.dim),
        )
        blocks = cfg.blocks if cfg.sequence else 0
        self.convs = nn.ModuleList(
            [ConvBlock(cfg.dim, cfg.kernel, cfg.dropout) for _ in range(blocks)]
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.dim, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.embed(frame_inputs(x, self.cfg.sequence)) * mask.unsqueeze(-1)
        for conv in self.convs:
            h = conv(h, mask) * mask.unsqueeze(-1)
        h = self.norm(h) * mask.unsqueeze(-1)
        pooled = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(pooled))


def _batch(views: list[np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max(len(v) for v in views)
    x = np.full((len(views), longest, N_VIEW, 2), np.nan, np.float32)
    mask = np.zeros((len(views), longest), bool)
    for i, v in enumerate(views):
        x[i, : len(v)] = v
        mask[i, : len(v)] = True
    return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


def _train(
    views: list[np.ndarray],
    labels: np.ndarray,
    cfg: LetterConfig,
    seed: int,
    device: torch.device,
) -> LetterNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LetterNet(len(ALPHABET), cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * math.ceil(len(views) / cfg.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    loss_of = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    net.train()
    for _ in range(cfg.epochs):
        order = rng.permutation(len(views))
        for at in range(0, len(order), cfg.batch):
            idx = order[at : at + cfg.batch]
            x, mask = _batch([fitted(varied(views[i], rng), cfg.max_len) for i in idx], device)
            loss = loss_of(net(x, mask), torch.from_numpy(labels[idx]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    net.eval()
    return net


def _probabilities(net: LetterNet, views: list[np.ndarray], batch: int = 64) -> np.ndarray:
    device = next(net.parameters()).device
    rows = []
    with torch.no_grad():
        for at in range(0, len(views), batch):
            x, mask = _batch([fitted(v, net.cfg.max_len) for v in views[at : at + batch]], device)
            rows.append(torch.softmax(net(x, mask).double(), dim=1).cpu().numpy())
    return np.concatenate(rows) if rows else np.zeros((0, len(ALPHABET)))


def _examples(store: Store) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """The views, letters (as places in the alphabet) and people of a letter store."""
    if store.meta.get("source_kind") != SOURCE_KIND:
        raise DataFormatError(f"{store.root}: not a store of letter samples")
    views, labels, people = [], [], []
    for i, it in enumerate(store.items):
        view = hand_view(store.clip(i), (it["span"][0], it["span"][1]), it["hands"] == "left")
        if view is None:
            continue
        views.append(view)
        labels.append(ALPHABET.index(it["letter"]))
        people.append(it["signer"])
    return views, np.array(labels, np.int64), people


def _counted(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    top = probs.argmax(1) if len(probs) else np.zeros(0, np.int64)
    sure = probs.max(1) if len(probs) else np.zeros(0)
    return {
        "samples": int(len(labels)),
        "right": int((top == labels).sum()),
        "at": {
            str(t): {
                "answered": int((sure >= t).sum()),
                "right": int(((sure >= t) & (top == labels)).sum()),
            }
            for t in THRESHOLDS
        },
    }


def check(
    store: Store,
    cfg: LetterConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """How well letters of a person who gave no samples are named: each person is left out
    in turn, a classifier is trained on the others and names that person's samples. For
    the classifier and for the per-frame baseline: samples and first guesses right, in all
    and per person and letter, the letters most often taken for another, and how many
    samples get an answer, and a right one, from each confidence in :data:`THRESHOLDS`."""
    cfg = cfg or LetterConfig()
    device = device or torch.device("cpu")
    views, labels, people = _examples(store)
    names = sorted(set(people))
    if len(names) < 2:
        raise ConfigError("leaving a person out needs letter samples of two people or more")
    who = np.array(people)
    report: dict[str, Any] = {
        "schema": "finsl.letter-check/1",
        "store_sha256": sha256_file(store.root / "store.json"),
        "people": len(names),
        "seed": seed,
    }
    for name, variant in (("classifier", cfg), ("per_frame", replace(cfg, sequence=False))):
        probs = np.zeros((len(views), len(ALPHABET)))
        for person in names:
            held = who == person
            train = [v for v, h in zip(views, held, strict=True) if not h]
            net = _train(train, labels[~held], variant, seed, device)
            probs[held] = _probabilities(net, [v for v, h in zip(views, held, strict=True) if h])
            if log:
                log(f"{name}: {person} left out, {int(held.sum())} samples named")
        top = probs.argmax(1)
        mixed = Counter(
            (ALPHABET[a], ALPHABET[b]) for a, b in zip(labels, top, strict=True) if a != b
        )
        report[name] = {
            "config": variant.to_dict(),
            **_counted(probs, labels),
            "per_person": {p: _counted(probs[who == p], labels[who == p]) for p in names},
            "per_letter": {
                a: {
                    "samples": int((labels == i).sum()),
                    "right": int(((labels == i) & (top == i)).sum()),
                }
                for i, a in enumerate(ALPHABET)
            },
            "confused": [[a, b, n] for (a, b), n in mixed.most_common(10)],
        }
    return report


@dataclass
class LetterModel:
    """A saved letter classifier."""

    net: LetterNet
    letters: tuple[str, ...]

    def classify(self, clip: np.ndarray, span: tuple[int, int], left: bool = False) -> Any:
        """The probability of every letter for the frames ``span`` of stored points at 25
        frames a second, as the sign finder cut them; None when the hand cannot be read
        (:func:`hand_view`). ``left`` is for a person who fingerspells with the left hand."""
        view = hand_view(clip, span, left)
        return None if view is None else _probabilities(self.net, [view])[0]


def fit_letters(
    store: Store,
    out: Path,
    cfg: LetterConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train the letter classifier on every sample of ``store`` and save it as
    ``out/letters.pt``, with what it was made from in ``out/letters.json``. Its accuracy
    on new people is what :func:`check` reports for the same store, not measured here."""
    cfg = cfg or LetterConfig()
    views, labels, people = _examples(store)
    missing = [a for i, a in enumerate(ALPHABET) if not (labels == i).any()]
    if missing:
        raise ConfigError(f"no sample of {', '.join(missing)}: every letter needs samples")
    net = _train(views, labels, cfg, seed, device or torch.device("cpu")).cpu()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": LETTER_SCHEMA,
            "layout": LAYOUT,
            "letters": list(ALPHABET),
            "config": cfg.to_dict(),
            "fps": store.meta["fps"],
            "state": net.state_dict(),
        },
        out / "letters.pt",
    )
    doc = {
        "schema": "finsl.letter-fit/1",
        "model_sha256": sha256_file(out / "letters.pt"),
        "store_sha256": sha256_file(store.root / "store.json"),
        "samples": len(views),
        "people": len(set(people)),
        "seed": seed,
        "config": cfg.to_dict(),
    }
    write_json(out / "letters.json", doc)
    return doc


def load_letters(path: Path) -> LetterModel:
    if not path.is_file():
        raise InputMissingError(f"letter model not found: {path}")
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(doc, dict) or doc.get("schema") != LETTER_SCHEMA:
        raise DataFormatError(f"{path}: not a {LETTER_SCHEMA} file (made by `finsl model letters`)")
    if doc["layout"] != LAYOUT:
        raise DataFormatError(f"{path}: feature layout differs from this code version")
    net = LetterNet(len(doc["letters"]), LetterConfig(**doc["config"]))
    net.load_state_dict(doc["state"])
    net.eval()
    return LetterModel(net, tuple(doc["letters"]))
