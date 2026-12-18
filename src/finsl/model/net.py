"""Isolated-sign recogniser: temporal convolutions and a transformer encoder.

The network follows the design family of the leading on-device entries in Google's
isolated-sign competition: a per-frame embedding of the landmark features, blocks that pair
a depthwise temporal convolution with a transformer encoder layer, masked average pooling
over time and a linear classifier. The backbone (everything before the classifier) is what
pretraining transfers; the classifier is replaced for each vocabulary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import math

import torch
from torch import nn

from . import features


@dataclass(frozen=True)
class NetConfig:
    dim: int = 192
    blocks: int = 3
    heads: int = 4
    ff_mult: int = 2
    kernel: int = 7
    dropout: float = 0.2
    head_dropout: float = 0.3
    max_len: int = 48
    # Add each hand's points relative to its own wrist, scaled by the hand's size (wrist to
    # middle-finger knuckle), to the frame inputs (issue 53). Changes the input width, so a
    # backbone pretrained without it does not load.
    hand_centric: bool = False
    # With hand_centric: the hand's size is the median wrist-to-middle-knuckle distance over
    # the clip's frames where it is found, instead of each frame's own (a size that does not
    # jitter with the frame-to-frame landmark noise).
    hand_size_median: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["hand_centric"]:  # files without the option stay as before
            del d["hand_centric"]
        if not d["hand_size_median"]:
            del d["hand_size_median"]
        return d


# Per frame: coordinates and frame-to-frame motion of every point (x, y), and one presence
# flag per part.
IN_FEATURES = features.N_POINTS * 4 + len(features.PRESENCE_PARTS)
HANDS = ("right_hand", "left_hand")
HAND_MIDDLE_KNUCKLE = 9
HAND_CENTRIC_FEATURES = len(HANDS) * features.N_HAND * 2


def in_features(cfg: NetConfig) -> int:
    return IN_FEATURES + (HAND_CENTRIC_FEATURES if cfg.hand_centric else 0)


def hand_centric_inputs(x: torch.Tensor, median_size: bool = False) -> torch.Tensor:
    """(B, T, N_POINTS, 2) -> (B, T, HAND_CENTRIC_FEATURES): every hand point minus the
    hand's wrist, divided by the wrist-to-middle-knuckle distance; zero where the hand is
    missing or degenerate (its presence flag is already in the frame inputs)."""
    out = []
    for part in HANDS:
        sl = features.SLICES[part]
        h = x[:, :, sl]  # (B, T, 21, 2)
        wrist = h[:, :, :1]
        size = torch.linalg.vector_norm(h[:, :, HAND_MIDDLE_KNUCKLE] - h[:, :, 0], dim=-1)
        if median_size:  # one size per clip: the median over the frames with the hand
            med = torch.nanmedian(torch.where(size > 1e-4, size, torch.full_like(size, math.nan)), dim=1).values
            size = torch.where(torch.isfinite(size), med[:, None].expand_as(size), size)
        ok = torch.isfinite(size) & (size > 1e-4)
        rel = (h - wrist) / torch.where(ok, size, torch.ones_like(size))[..., None, None]
        rel = torch.where(ok[..., None, None], torch.nan_to_num(rel, nan=0.0), torch.zeros_like(rel))
        out.append(rel.reshape(*x.shape[:2], -1))
    return torch.cat(out, dim=-1)


def frame_inputs(x: torch.Tensor) -> torch.Tensor:
    """(B, T, N_POINTS, 2) with NaN for missing points -> (B, T, IN_FEATURES).

    Missing coordinates become zero and their presence flag carries the information; the
    motion of a point is zero unless it is present in both frames.
    """
    present = torch.isfinite(x[..., 0])  # (B, T, P)
    xz = torch.nan_to_num(x, nan=0.0)
    vel = torch.zeros_like(xz)
    both = present[:, 1:] & present[:, :-1]
    vel[:, 1:] = (xz[:, 1:] - xz[:, :-1]) * both.unsqueeze(-1)
    flags = torch.stack(
        [present[:, :, features.SLICES[p].start].float() for p in features.PRESENCE_PARTS], dim=-1
    )
    b, t = x.shape[:2]
    return torch.cat([xz.reshape(b, t, -1), vel.reshape(b, t, -1), flags], dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(dim * 2, dim * 2, kernel, padding=kernel // 2, groups=dim * 2)
        # Per-frame normalisation: batch statistics would mix in padded frames and differ
        # between batched training and single-clip inference.
        self.post_norm = nn.LayerNorm(dim * 2)
        self.act = nn.SiLU()
        self.project = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.expand(self.norm(h)) * mask.unsqueeze(-1)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.act(self.post_norm(y))
        return h + self.drop(self.project(y))


class SignNet(nn.Module):
    def __init__(self, n_classes: int, cfg: NetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or NetConfig()
        c = self.cfg
        self.embed = nn.Sequential(
            nn.Linear(in_features(c), c.dim * 2),
            nn.LayerNorm(c.dim * 2),
            nn.SiLU(),
            nn.Linear(c.dim * 2, c.dim),
        )
        self.pos = nn.Parameter(torch.zeros(1, c.max_len, c.dim))
        nn.init.normal_(self.pos, std=0.02)
        self.convs = nn.ModuleList([ConvBlock(c.dim, c.kernel, c.dropout) for _ in range(c.blocks)])
        self.attn = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    c.dim,
                    c.heads,
                    c.dim * c.ff_mult,
                    c.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(c.blocks)
            ]
        )
        self.norm = nn.LayerNorm(c.dim)
        self.head_drop = nn.Dropout(c.head_dropout)
        self.head = nn.Linear(c.dim, n_classes)

    def embed_clip(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Backbone: (B, T, P, 2), (B, T) bool -> (B, dim) clip embedding."""
        t = x.shape[1]
        f = frame_inputs(x)
        if self.cfg.hand_centric:
            f = torch.cat([f, hand_centric_inputs(x, self.cfg.hand_size_median)], dim=-1)
        h = self.embed(f) + self.pos[:, :t]
        h = h * mask.unsqueeze(-1)
        for conv, attn in zip(self.convs, self.attn, strict=True):
            h = conv(h, mask)
            h = attn(h, src_key_padding_mask=~mask)
        h = self.norm(h) * mask.unsqueeze(-1)
        return h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_drop(self.embed_clip(x, mask)))

    def backbone_state(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("head.")}

    def load_backbone(self, state: dict[str, torch.Tensor]) -> None:
        # A backbone trained without the hand-centric inputs loads into a network with them:
        # the weights of the new input columns start at zero, so the loaded network computes
        # exactly what the backbone did until training moves them.
        w = state.get("embed.0.weight")
        own = self.embed[0].weight
        if w is not None and w.shape[0] == own.shape[0] and w.shape[1] < own.shape[1]:
            state = dict(state)
            state["embed.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], own.shape[1] - w.shape[1], dtype=w.dtype)], dim=1)
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("head.")]
        if bad or unexpected:
            raise ValueError(f"backbone mismatch: missing {bad}, unexpected {unexpected}")
