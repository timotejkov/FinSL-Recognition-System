"""Where the signs are in a stream: a tag for every frame.

The classifier names a sign that has been cut out; this model does the cutting. It reads a
stream of landmarks frame by frame and gives each frame one of three tags: a sign begins
here, a sign goes on, or no sign. Signing against not signing is the first two against the
third (Moryossef et al. 2020, "Real-time sign language detection using human pose
estimation"); the begin tag separates signs that follow each other without a pause
(Moryossef et al. 2023, "Linguistically motivated sign language segmentation"). It is
trained on corpus recordings and the spans of their annotated tokens (a stream store), and
knows no vocabulary.

The network reads forward only and answers ``delay`` frames late, so the same weights tag a
recording and a camera stream alike. What it sees of a frame is where the points are
relative to the shoulders of the last few seconds, how far each moved since the frame
before, and whether each hand was found.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .. import __version__
from ..errors import ConfigError, DataFormatError, InputMissingError
from ..io_utils import sha256_file, utc_now, write_json
from . import features
from .occlusion import Occlusion, occlude
from .store import LAYOUT, Store
from .train import resolve_device

TAGGER_SCHEMA = "finsl.sign-tagger/1"
BEGIN, INSIDE, OUTSIDE = 0, 1, 2
N_INPUTS = 4 * features.N_POINTS + 2
# Signs made one at a time: a sign is over after this long without signing.
SINGLE_PAUSE_MS = 600
# A frame belongs to a sign when the probability of a sign (begin and inside together)
# is above this.
MIN_SIGNING = 0.5


@dataclass(frozen=True)
class TaggerConfig:
    dim: int = 128
    layers: int = 2
    # Frames between a frame and its tag: what the network sees of the future.
    delay: int = 6
    # The begin tag covers this many frames around the first frame of a token: one frame in
    # a sign of ten is too rare and too exactly placed to learn (measured: its probability
    # never passed 0.35).
    begin_frames: int = 3
    # A sign is split where the begin probability peaks above this; saved with the tagger.
    begin: float = 0.3
    # Shoulder position and width are averaged over this many frames up to the present.
    reference_frames: int = 75
    chunk: int = 250  # frames of a training example
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    # Augmentation. Size and place of the signer cancel against the shoulders, so what is
    # varied is what does not: x against y, the tilt of the camera, hands that tracking
    # loses, and a camera slower than the model frame rate, which repeats frames.
    stretch: tuple[float, float] = (0.9, 1.1)
    rotate_deg: float = 10.0
    hand_drop: float = 0.05  # share of frames that lose a hand
    # Points a webcam loses (see occlusion.Occlusion): a hand missed for runs of frames, one
    # hand missing throughout, a picture that ends early. 0: off.
    hand_miss: float = 0.0
    one_hand: float = 0.0
    edge_cut: float = 0.0
    slow_camera: float = 0.3  # share of examples seen through a slower camera
    slow_fps: tuple[float, float] = (12.0, 20.0)
    device: str = "auto"

    def __post_init__(self) -> None:
        if min(self.dim, self.layers, self.reference_frames, self.chunk, self.epochs) < 1:
            raise ConfigError("tagger settings must be positive")
        if self.begin_frames < 1 or not 0 < self.begin < 1:
            raise ConfigError("begin_frames must be 1 or more and begin between 0 and 1")
        if self.delay < 0 or self.delay >= self.chunk:
            raise ConfigError("delay must be 0 or more and shorter than a chunk")
        try:
            self.occlusion()
        except ValueError as e:
            raise ConfigError(str(e)) from e

    def occlusion(self) -> Occlusion:
        return Occlusion(self.hand_miss, self.one_hand, self.edge_cut)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "stretch": list(self.stretch), "slow_fps": list(self.slow_fps)}


def reference(points: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """For every frame, the mean shoulder midpoint (T, 2) and shoulder width (T,) over the
    last ``frames`` frames up to and including it that show both shoulders; NaN before the
    first such frame."""
    sl = features.SLICES["pose"]
    ls = points[:, sl.start + features.POSE_POINTS.index(features.L_SHOULDER)].astype(np.float64)
    rs = points[:, sl.start + features.POSE_POINTS.index(features.R_SHOULDER)].astype(np.float64)
    ok = np.isfinite(ls).all(axis=1) & np.isfinite(rs).all(axis=1)
    values = np.concatenate([(ls + rs) / 2.0, np.linalg.norm(ls - rs, axis=1)[:, None]], axis=1)
    values[~ok] = 0.0

    def window_sum(x: np.ndarray) -> np.ndarray:
        total = np.cumsum(x, axis=0)
        total[frames:] -= total[:-frames].copy()
        return total

    count = window_sum(ok.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = window_sum(values) / count[:, None]
    mean[count == 0] = np.nan
    mean[mean[:, 2] < 1e-4] = np.nan
    return mean[:, :2], mean[:, 2]


def inputs(points: np.ndarray, frames: int) -> np.ndarray:
    """What the network reads of stored points (T, N_POINTS, 2): for every frame the
    positions relative to the shoulders (:func:`reference`), their change since the frame
    before, and whether each hand was found; (T, N_INPUTS), 0 for what is missing."""
    centre, width = reference(points, frames)
    pos = (points.astype(np.float64) - centre[:, None]) / width[:, None, None]
    move = np.diff(pos, axis=0, prepend=pos[:1])
    hands = [
        np.isfinite(points[:, features.SLICES[h].start, 0]) for h in ("right_hand", "left_hand")
    ]
    x = np.concatenate(
        [pos.reshape(len(pos), -1), move.reshape(len(pos), -1), np.stack(hands, axis=1)], axis=1
    )
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def tags(tokens: list[list[Any]], length: int, begin_frames: int = 1) -> np.ndarray:
    """The tag of every frame of a stream with these tokens ([first frame, end frame, ...]):
    BEGIN on the ``begin_frames`` frames centred on the first frame of each token, INSIDE
    on its others, OUTSIDE elsewhere. A token that starts after another and ends no later
    than it is part of that one."""
    out = np.full(length, OUTSIDE, np.int64)
    for s0, s1, *_ in tokens:
        out[s0:s1] = INSIDE
    spans = [(int(t[0]), int(t[1])) for t in tokens]
    for s0, s1 in spans:
        # The other hand of a sign in progress, annotated as a token of its own, begins
        # nothing.
        within = any(a < s0 and s1 <= b for a, b in spans)
        if s0 < length and not within:
            before = (begin_frames - 1) // 2
            out[max(0, s0 - before) : min(s1, s0 - before + begin_frames)] = BEGIN
    return out


class TaggerNet(nn.Module):
    def __init__(self, dim: int, layers: int) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_INPUTS, dim), nn.ReLU())
        self.rnn = nn.GRU(dim, dim, num_layers=layers, batch_first=True)
        self.out = nn.Linear(dim, 3)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, state = self.rnn(self.inp(x), state)
        return self.out(h), state


def decode(
    probs: np.ndarray,
    begin: float,
    min_frames: int = 3,
    pause: int = 1,
    min_signing: float = MIN_SIGNING,
) -> list[tuple[int, int]]:
    """The signs in a stream of tag probabilities (T, 3), as [first frame, end frame): a
    sign runs while the probability of a sign (begin and inside together) is above
    ``min_signing``, and is split where the begin tag peaks above ``begin``. It ends with
    the first of ``pause`` frames of no sign in a row; a shorter stretch of no sign is
    part of the sign. Signs shorter than ``min_frames`` are dropped."""
    b = probs[:, BEGIN]
    out: list[tuple[int, int]] = []
    start: int | None = None
    gap: int | None = None  # where the stretch of no sign that the sign is in began
    for t in range(len(probs)):
        signing = probs[t, OUTSIDE] < 1.0 - min_signing
        if start is None:
            start, gap = (t, None) if signing else (None, None)
        elif not signing:
            gap = t if gap is None else gap
            if t + 1 - gap >= pause:
                out.append((start, gap))
                start = gap = None
        else:
            gap = None
            peak = b[t] > begin and b[t] > b[t - 1] and (t + 1 == len(b) or b[t] >= b[t + 1])
            if peak and t - start >= min_frames:
                out.append((start, t))
                start = t
    if start is not None:
        out.append((start, len(probs) if gap is None else gap))
    return [(s0, s1) for s0, s1 in out if s1 - s0 >= min_frames]


def match(
    found: list[tuple[int, int]], truth: list[tuple[int, int]], min_overlap: float = 0.5
) -> int:
    """How many found signs are a true one: pairs whose overlap is at least ``min_overlap``
    of their union, each sign in at most one pair, best pairs first."""
    pairs = []
    for i, (a0, a1) in enumerate(found):
        for j, (b0, b1) in enumerate(truth):
            shared = min(a1, b1) - max(a0, b0)
            if shared > 0 and shared / (max(a1, b1) - min(a0, b0)) >= min_overlap:
                pairs.append((shared / (max(a1, b1) - min(a0, b0)), i, j))
    used_i: set[int] = set()
    used_j: set[int] = set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return len(used_i)


@dataclass
class Tagger:
    """A saved tagger with what it needs to be used."""

    net: TaggerNet
    fps: float
    delay: int
    reference_frames: int
    begin: float  # where :func:`decode` splits signs, as chosen for this tagger

    def probabilities(self, clip: np.ndarray) -> np.ndarray:
        """Tag probabilities (T, 3) for stored points (T, N_POINTS, 2) at the tagger's
        frame rate. The last ``delay`` frames are tagged as a stream that ends there."""
        if len(clip) == 0:
            return np.zeros((0, 3))
        x = inputs(clip, self.reference_frames)
        x = np.concatenate([x, np.zeros((self.delay, x.shape[1]), np.float32)])
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(x)[None])
        p = torch.softmax(logits[0].double(), dim=1).numpy()
        return np.asarray(p[self.delay :])

    def cutting(self, single: bool = False) -> tuple[float, int]:
        """The begin threshold and pause (frames) to cut with. ``single`` is for signs
        made one at a time with a pause between them: such a sign is never split, and
        ends only after :data:`SINGLE_PAUSE_MS` without signing. On dictionary clips the
        rule for running signing cut a third of the signs in two; this one gives one cut
        for 95% of them."""
        return (math.inf, round(SINGLE_PAUSE_MS * self.fps / 1000)) if single else (self.begin, 1)

    def segments(
        self,
        clip: np.ndarray,
        begin: float | None = None,
        min_frames: int = 3,
        single: bool = False,
        min_signing: float = MIN_SIGNING,
    ) -> list[tuple[int, int]]:
        """The signs in ``clip`` as [first frame, end frame). ``begin`` replaces the
        tagger's own threshold; single signs are not split, so the two exclude each other.
        ``min_signing`` is the probability of a sign above which a frame belongs to one."""
        if single and begin is not None:
            raise ConfigError("signs made one at a time are not split: begin does not apply")
        threshold, pause = self.cutting(single)
        probs = self.probabilities(clip)
        return decode(probs, begin or threshold, min_frames, pause, min_signing)


class TagStream:
    """Tags a stream as it comes, one frame at a time, with the answers
    :meth:`Tagger.probabilities` gives for the same frames as a clip (but for a clip's last
    ``delay`` frames, which a stream has not ended on yet)."""

    def __init__(self, tagger: Tagger) -> None:
        self.tagger = tagger
        self._shoulders: deque[np.ndarray | None] = deque(maxlen=tagger.reference_frames)
        self._pos: np.ndarray | None = None
        self._state: torch.Tensor | None = None
        self._seen = 0

    def step(self, points: np.ndarray) -> np.ndarray | None:
        """Add the stored points (N_POINTS, 2) of the next frame. Returns the tag
        probabilities (3,) of the frame ``delay`` frames before it, None while there is
        none yet."""
        sl = features.SLICES["pose"]
        ls = points[sl.start + features.POSE_POINTS.index(features.L_SHOULDER)].astype(np.float64)
        rs = points[sl.start + features.POSE_POINTS.index(features.R_SHOULDER)].astype(np.float64)
        ok = bool(np.isfinite(ls).all() and np.isfinite(rs).all())
        self._shoulders.append(
            np.array([*(ls + rs) / 2.0, np.linalg.norm(ls - rs)]) if ok else None
        )
        seen = [v for v in self._shoulders if v is not None]
        ref = np.mean(seen, axis=0) if seen else np.full(3, np.nan)
        if ref[2] < 1e-4:
            ref = np.full(3, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            pos = (points.astype(np.float64) - ref[:2]) / ref[2]
        move = pos - (self._pos if self._pos is not None else pos)
        self._pos = pos
        hands = [
            np.isfinite(points[features.SLICES[h].start, 0]) for h in ("right_hand", "left_hand")
        ]
        x = np.concatenate([pos.reshape(-1), move.reshape(-1), hands])
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        with torch.no_grad():
            logits, self._state = self.tagger.net(torch.from_numpy(x)[None, None], self._state)
        self._seen += 1
        if self._seen <= self.tagger.delay:
            return None
        return np.asarray(torch.softmax(logits[0, 0].double(), dim=0).numpy())


class Cutter:
    """:func:`decode` for a stream: fed the tag probabilities frame by frame, it gives each
    sign as soon as it has ended: one frame after its last where a begin peak splits two
    signs (the peak shows only with the frame after it), and with the last of the
    ``pause`` frames of no sign that end it otherwise."""

    def __init__(
        self,
        begin: float,
        min_frames: int = 3,
        pause: int = 1,
        min_signing: float = MIN_SIGNING,
    ) -> None:
        self.begin, self.min_frames, self.pause = begin, min_frames, pause
        self.min_signing = min_signing
        self._start: int | None = None
        self._gap: int | None = None
        self._recent: list[np.ndarray] = []  # probabilities of the last two frames
        self._t = 0  # frames taken in

    @property
    def signing(self) -> bool:
        """A sign is in progress."""
        return self._start is not None

    @property
    def pausing(self) -> bool:
        """The sign in progress has stopped, and ends unless signing goes on within the
        pause."""
        return self._gap is not None

    def _decide(self, last: bool) -> tuple[int, int] | None:
        """Handle the frame before the newest one (the newest itself when ``last``)."""
        t = self._t - 1 if last else self._t - 2
        now = self._recent[-1] if last else self._recent[-2]
        signing = bool(now[OUTSIDE] < 1.0 - self.min_signing)
        cut = None
        if self._start is None:
            self._start, self._gap = (t, None) if signing else (None, None)
        elif not signing:
            self._gap = t if self._gap is None else self._gap
            if t + 1 - self._gap >= self.pause:
                cut = (self._start, self._gap)
                self._start = self._gap = None
        else:
            self._gap = None
            before = self._recent[-2] if last else self._recent[-3]
            peak = (
                now[BEGIN] > self.begin
                and now[BEGIN] > before[BEGIN]
                and (last or now[BEGIN] >= self._recent[-1][BEGIN])
            )
            if peak and t - self._start >= self.min_frames:
                cut = (self._start, t)
                self._start = t
        return cut if cut is not None and cut[1] - cut[0] >= self.min_frames else None

    def step(self, probs: np.ndarray) -> tuple[int, int] | None:
        """Add the tag probabilities (3,) of the next frame; returns [first frame, end
        frame) of a sign that has ended, counting frames from the first one fed."""
        self._recent = [*self._recent[-2:], probs]
        self._t += 1
        return self._decide(last=False) if self._t >= 2 else None

    def end(self) -> list[tuple[int, int]]:
        """The stream ended: the signs not yet given."""
        if self._t == 0:
            return []
        self._recent = [self._recent[0], *self._recent] if len(self._recent) < 2 else self._recent
        out = [self._decide(last=True)]
        if self._start is not None:
            out.append((self._start, self._t if self._gap is None else self._gap))
            self._start = self._gap = None
        self._t = 0
        return [c for c in out if c is not None and c[1] - c[0] >= self.min_frames]


def load_tagger(path: Path) -> Tagger:
    if not path.is_file():
        raise InputMissingError(f"tagger not found: {path}")
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(doc, dict) or doc.get("schema") != TAGGER_SCHEMA:
        raise DataFormatError(f"{path}: not a {TAGGER_SCHEMA} file (made by `finsl model tagger`)")
    if doc["layout"] != LAYOUT:
        raise DataFormatError(f"{path}: feature layout differs from this code version")
    net = TaggerNet(int(doc["dim"]), int(doc["layers"]))
    net.load_state_dict(doc["state"])
    net.eval()
    return Tagger(
        net,
        float(doc["fps"]),
        int(doc["delay"]),
        int(doc["reference_frames"]),
        float(doc["begin"]),
    )


def _spans(tokens: list[list[Any]]) -> list[tuple[int, int]]:
    """Token spans, each once (the two hands of a sign can be annotated as two tokens)."""
    return sorted({(int(t[0]), int(t[1])) for t in tokens})


BEGIN_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)


def evaluate(tagger: Tagger, store: Store, items: list[int]) -> dict[str, Any]:
    """How well the tagger marks the streams ``items`` of a stream store: the share of
    frames it calls signing or not as annotated, and the signs it cuts against the tokens
    (a cut sign is right when it overlaps a token by half of their union or more), for
    each of BEGIN_THRESHOLDS."""
    frames = agree = signing = called = both = truth = 0
    found = dict.fromkeys(BEGIN_THRESHOLDS, 0)
    right = dict.fromkeys(BEGIN_THRESHOLDS, 0)
    for i in items:
        clip = store.clip(i)
        probs = tagger.probabilities(clip)
        is_sign = tags(store.items[i]["tokens"], len(clip)) != OUTSIDE
        said = probs[:, OUTSIDE] < 0.5
        frames += len(clip)
        agree += int((is_sign == said).sum())
        signing += int(is_sign.sum())
        called += int(said.sum())
        both += int((is_sign & said).sum())
        spans = _spans(store.items[i]["tokens"])
        truth += len(spans)
        for begin in BEGIN_THRESHOLDS:
            cut = decode(probs, begin)
            found[begin] += len(cut)
            right[begin] += match(cut, spans)

    def cuts(begin: float) -> dict[str, Any]:
        precision = right[begin] / found[begin] if found[begin] else 0.0
        recall = right[begin] / truth if truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if right[begin] else 0.0
        return {
            "segments": found[begin],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    return {
        "streams": len(items),
        "minutes": round(frames / tagger.fps / 60.0, 1),
        "frame_accuracy": round(agree / frames, 4) if frames else None,
        "signing_share": round(signing / frames, 4) if frames else None,
        "signing_frames_found": round(both / signing, 4) if signing else None,
        "called_frames_signing": round(both / called, 4) if called else None,
        "tokens": truth,
        "segments_by_begin_threshold": {f"{b:g}": cuts(b) for b in BEGIN_THRESHOLDS},
    }


def fit_tagger(
    store: Store,
    cfg: TaggerConfig,
    out: Path,
    *,
    seed: int = 0,
    holdout_fold: int | None = None,
    dictionary: Store | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train a tagger on the streams of a stream store and save it as ``tagger.pt``.

    With ``holdout_fold``, the streams of that fold's signers are left out of training and
    the tagger is scored on them (:func:`evaluate`); without, every stream with a fold is
    trained on and there is no score. The clips of a ``dictionary`` store are trained on as
    well, each a stream with one sign, its span: a signer at rest who makes one sign and
    rests again, which corpus recordings of continuous signing hardly show.
    """
    if store.meta.get("source_kind") != "stream":
        raise DataFormatError(f"{store.root}: not a stream store (`finsl model store streams`)")
    if dictionary is not None and (
        dictionary.meta.get("source_kind") != "dictionary"
        or dictionary.meta["layout"] != store.meta["layout"]
        or dictionary.meta["fps"] != store.meta["fps"]
    ):
        raise DataFormatError(f"{dictionary.root}: not a dictionary store of the same layout")
    folded = [i for i, it in enumerate(store.items) if it.get("fold") is not None]
    train = [i for i in folded if store.items[i]["fold"] != holdout_fold]
    held = [i for i in folded if store.items[i]["fold"] == holdout_fold]
    if not train or (holdout_fold is not None and not held):
        raise DataFormatError(f"{store.root}: no streams to train on or none in the held-out fold")
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 3])
    device = resolve_device(cfg.device)
    net = TaggerNet(cfg.dim, cfg.layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # What is trained on: (store, item, tags of its frames).
    sources = [
        (store, i, tags(store.items[i]["tokens"], store.items[i]["length"], cfg.begin_frames))
        for i in train
    ]
    if dictionary is not None:
        for i, it in enumerate(dictionary.items):
            sources.append((dictionary, i, tags([it["span"]], it["length"], cfg.begin_frames)))
    lengths = np.array([len(y) for _, _, y in sources], np.float64)
    steps = max(1, int(lengths.sum() / (cfg.chunk * cfg.batch_size)))
    total = steps * cfg.epochs
    lead = cfg.reference_frames  # frames before a chunk that only settle the reference
    fps = float(store.meta["fps"])

    def example() -> tuple[np.ndarray, np.ndarray]:
        src, i, target = sources[int(rng.choice(len(sources), p=lengths / lengths.sum()))]
        n = len(target)
        a = int(rng.integers(0, max(1, n - cfg.chunk + 1)))
        b = min(n, a + cfg.chunk)
        at = src.items[i]["offset"]
        clip = np.array(src.frames[at + max(0, a - lead) : at + b], np.float32)
        if rng.random() < cfg.slow_camera:
            # Each frame shows what a camera of that rate last delivered.
            step = fps / rng.uniform(*cfg.slow_fps)
            clip = clip[(np.floor(np.arange(len(clip)) / step) * step).astype(np.int64)]
        if rng.integers(2):
            clip = features.mirror(clip)
        frame = features.shoulder_frame(clip) if cfg.occlusion() else None
        if frame is not None:
            # Either hand may be the one a signer leaves out: the mirroring above already
            # shows every signer both ways round.
            occlude(clip, cfg.occlusion(), rng, "left", frame[0], frame[1])
        angle = math.radians(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
        turn = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], np.float32
        )
        turn[0] *= rng.uniform(*cfg.stretch)
        clip = clip @ turn.T
        for hand in ("right_hand", "left_hand"):
            clip[rng.random(len(clip)) < cfg.hand_drop, features.SLICES[hand]] = np.nan
        x = inputs(clip, cfg.reference_frames)[a - max(0, a - lead) :]
        y = target[a:b]
        # The answer for a frame comes ``delay`` frames later; the first ones have none.
        y = np.concatenate([np.full(cfg.delay, -100), y])[: len(y)]
        pad = cfg.chunk - len(x)
        if pad:
            x = np.concatenate([x, np.zeros((pad, x.shape[1]), np.float32)])
            y = np.concatenate([y, np.full(pad, -100)])
        return x, y

    net.train()
    done = 0
    for epoch in range(cfg.epochs):
        losses = []
        for _ in range(steps):
            batch = [example() for _ in range(cfg.batch_size)]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            y = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
            for group in opt.param_groups:
                group["lr"] = cfg.lr * 0.5 * (1 + math.cos(math.pi * done / total))
            logits, _ = net(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 3), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            done += 1
            losses.append(float(loss))
        if log:
            log(f"epoch {epoch + 1}/{cfg.epochs} loss {np.mean(losses):.4f}")
    net = net.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": TAGGER_SCHEMA,
            "layout": store.meta["layout"],
            "fps": store.meta["fps"],
            "dim": cfg.dim,
            "layers": cfg.layers,
            "delay": cfg.delay,
            "reference_frames": cfg.reference_frames,
            "begin": cfg.begin,
            "state": net.state_dict(),
        },
        out / "tagger.pt",
    )
    tagger = load_tagger(out / "tagger.pt")
    report = {
        "schema": "finsl.tagger-fit/1",
        "tagger_sha256": sha256_file(out / "tagger.pt"),
        "train_streams": len(train),
        "train_minutes": round(float(lengths.sum()) / fps / 60.0, 1),
        "dictionary_clips": len(sources) - len(train),
        "signing_share_trained": round(
            float(np.mean(np.concatenate([y for _, _, y in sources]) != OUTSIDE)), 4
        ),
        "holdout_fold": holdout_fold,
        "held_out": evaluate(tagger, store, held) if held and holdout_fold is not None else None,
        "seed": seed,
        "config": cfg.to_dict(),
        "store_sha256": sha256_file(store.root / "store.json"),
        "dictionary_store_sha256": sha256_file(dictionary.root / "store.json")
        if dictionary is not None
        else None,
        "device": device.type,
        "torch_version": torch.__version__,
        "code_version": __version__,
        "generated_at": utc_now(),
        "licence": "CC-BY-NC-SA-4.0",
    }
    write_json(out / "tagger.json", report)
    return report
