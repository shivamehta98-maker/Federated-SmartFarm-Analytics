"""Structured pruning helpers for SmartFarmNet.

Implements:
- Attention-head pruning (mask lowest-importance heads)
- FFN-neuron pruning (mask lowest-importance hidden neurons)
- Global mask synchronization (server computes mask from client importance stats)

Importance is computed using weight magnitudes (simple, deterministic baseline).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from smartfarmnet.models.vit_tabular import ViTTabular


@dataclass
class PruningMasks:
    head_masks: torch.Tensor  # (L, H)
    neuron_masks: torch.Tensor  # (L, FF)

    @property
    def sparsity(self) -> float:
        # fraction of pruned units (heads+neurons)
        h_pruned = float((self.head_masks == 0).float().mean().item())
        n_pruned = float((self.neuron_masks == 0).float().mean().item())
        return 0.5 * (h_pruned + n_pruned)


def _topk_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """Return 1/0 mask keeping top-k scores."""
    n = scores.numel()
    k = max(1, int(round(n * keep_ratio)))
    # keep largest k
    _, idx = torch.topk(scores, k=k, largest=True)
    mask = torch.zeros_like(scores)
    mask[idx] = 1.0
    return mask


def compute_importance(model: ViTTabular) -> Dict[str, torch.Tensor]:
    """Compute per-layer head and neuron importance (magnitude-based).

    Returns:
      - head_scores: (L, H)
      - neuron_scores: (L, FF)
    """
    head_scores: List[torch.Tensor] = []
    neuron_scores: List[torch.Tensor] = []

    for blk in model.blocks:
        # Head importance: L2 norm of QKV weights per head block
        # qkv weight: (3*d_model, d_model)
        W = blk.attn.qkv.weight.data  # (3D, D)
        D = blk.attn.d_model
        H = blk.attn.n_heads
        d_head = blk.attn.d_head

        # reshape to (3, H, d_head, D)
        W_ = W.view(3, H, d_head, D)
        scores = torch.sqrt((W_ ** 2).mean(dim=(0, 2, 3)) + 1e-12)  # (H,)
        head_scores.append(scores)

        # Neuron importance: L2 norm of fc1 weights per neuron
        W1 = blk.ff.fc1.weight.data  # (FF, D)
        ns = torch.sqrt((W1 ** 2).mean(dim=1) + 1e-12)  # (FF,)
        neuron_scores.append(ns)

    return {
        "head_scores": torch.stack(head_scores, dim=0),
        "neuron_scores": torch.stack(neuron_scores, dim=0),
    }


def make_masks_from_scores(head_scores: torch.Tensor, neuron_scores: torch.Tensor,
                           head_prune_ratio: float, ffn_prune_ratio: float) -> PruningMasks:
    L, H = head_scores.shape
    _, FF = neuron_scores.shape
    head_keep = 1.0 - head_prune_ratio
    ffn_keep = 1.0 - ffn_prune_ratio

    head_masks = torch.stack([_topk_mask(head_scores[l], head_keep) for l in range(L)], dim=0)
    neuron_masks = torch.stack([_topk_mask(neuron_scores[l], ffn_keep) for l in range(L)], dim=0)
    return PruningMasks(head_masks=head_masks, neuron_masks=neuron_masks)


def aggregate_importance(client_importances: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Server-side aggregation of importance scores (mean)."""
    head = torch.stack([ci["head_scores"] for ci in client_importances], dim=0).mean(dim=0)
    neu = torch.stack([ci["neuron_scores"] for ci in client_importances], dim=0).mean(dim=0)
    return {"head_scores": head, "neuron_scores": neu}


def apply_masks(model: ViTTabular, masks: PruningMasks) -> None:
    model.set_structured_masks(masks.head_masks.to(next(model.parameters()).device),
                               masks.neuron_masks.to(next(model.parameters()).device))
