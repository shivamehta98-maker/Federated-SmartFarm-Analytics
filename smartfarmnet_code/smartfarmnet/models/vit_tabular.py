"""Tabular-ViT (feature-as-token) for yield classification/regression.

Small transformer encoder suitable for CPU demos:
- Each scalar feature becomes a token (linear projection to d_model)
- A learnable [CLS] token summarizes the sequence
- Supports structured pruning via head and neuron masks

Readable reference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ViTTabularConfig:
    num_features: int
    num_classes: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_ff: int = 128
    dropout: float = 0.1
    task: str = "classification"  # classification | regression


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Structured pruning mask (1=keep, 0=pruned)
        self.register_buffer("head_mask", torch.ones(n_heads))

    def set_head_mask(self, mask: torch.Tensor) -> None:
        mask = mask.detach().to(self.head_mask.device).float()
        assert mask.shape == (self.n_heads,)
        self.head_mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        attn_probs = self.dropout(F.softmax(attn_scores, dim=-1))
        out = attn_probs @ v

        out = out * self.head_mask.view(1, self.n_heads, 1, 1)
        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.fc2 = nn.Linear(dim_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer("neuron_mask", torch.ones(dim_ff))

    def set_neuron_mask(self, mask: torch.Tensor) -> None:
        mask = mask.detach().to(self.neuron_mask.device).float()
        assert mask.shape == (self.neuron_mask.numel(),)
        self.neuron_mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = h * self.neuron_mask.view(1, 1, -1)
        h = self.dropout(h)
        h = self.dropout(self.fc2(h))
        return h


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, dim_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class ViTTabular(nn.Module):
    def __init__(self, cfg: ViTTabularConfig):
        super().__init__()
        self.cfg = cfg

        self.feature_proj = nn.Linear(1, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.num_features + 1, cfg.d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            EncoderBlock(cfg.d_model, cfg.n_heads, cfg.dim_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

        if cfg.task == "classification":
            self.head = nn.Linear(cfg.d_model, cfg.num_classes)
        elif cfg.task == "regression":
            self.head = nn.Linear(cfg.d_model, 1)
        else:
            raise ValueError(f"Unknown task: {cfg.task}")

        self._init_params()

    def _init_params(self) -> None:
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    @torch.no_grad()
    def set_structured_masks(self, head_masks: Optional[torch.Tensor] = None,
                             neuron_masks: Optional[torch.Tensor] = None) -> None:
        if head_masks is not None:
            assert head_masks.shape == (self.cfg.n_layers, self.cfg.n_heads)
            for i, blk in enumerate(self.blocks):
                blk.attn.set_head_mask(head_masks[i])

        if neuron_masks is not None:
            assert neuron_masks.shape == (self.cfg.n_layers, self.cfg.dim_ff)
            for i, blk in enumerate(self.blocks):
                blk.ff.set_neuron_mask(neuron_masks[i])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, F = x.shape
        assert F == self.cfg.num_features

        tokens = self.feature_proj(x.view(B, F, 1))
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        x = self.dropout(x + self.pos_emb)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln(x)
        cls_out = x[:, 0]
        return self.head(cls_out)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
