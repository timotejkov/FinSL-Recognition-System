"""Isolated-sign recogniser: temporal convolutions and a transformer encoder (PRD AD-3).

The network follows the design family of the leading on-device entries in Google's
isolated-sign competition: a per-frame embedding of the landmark features, blocks that pair
a depthwise temporal convolution with a transformer encoder layer, masked average pooling
over time and a linear classifier. The backbone (everything before the classifier) is what
pretraining transfers; the classifier is replaced for each vocabulary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from . import features as F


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Per frame: coordinates and frame-to-frame motion of every point (x, y), and one presence
# flag per part.
IN_FEATURES = F.N_POINTS * 4 + len(F.PRESENCE_PARTS)


def frame_inputs(x: torch.Tensor) -> torch.Tensor:
    """(B, T, N_POINTS, 2) with NaN for missing points -> (B, T, IN_FEATURES).

    Missing coordinates become zero and their presence flag carries the information
    (FR-PRE-02); the motion of a point is zero unless it is present in both frames.
    """
    present = torch.isfinite(x[..., 0])  # (B, T, P)
    xz = torch.nan_to_num(x, nan=0.0)
    vel = torch.zeros_like(xz)
    both = present[:, 1:] & present[:, :-1]
    vel[:, 1:] = (xz[:, 1:] - xz[:, :-1]) * both.unsqueeze(-1)
    flags = torch.stack(
        [present[:, :, F.SLICES[p].start].float() for p in F.PRESENCE_PARTS], dim=-1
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
            nn.Linear(IN_FEATURES, c.dim * 2),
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
        h = self.embed(frame_inputs(x)) + self.pos[:, :t]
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
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("head.")]
        if bad or unexpected:
            raise ValueError(f"backbone mismatch: missing {bad}, unexpected {unexpected}")
