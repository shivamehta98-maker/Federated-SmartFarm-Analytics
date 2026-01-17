from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from smartfarmnet.data import DatasetBundle, make_federated_partitions
from smartfarmnet.models.vit_tabular import ViTTabular, ViTTabularConfig
from smartfarmnet.pruning import (
    aggregate_importance,
    apply_masks,
    compute_importance,
    make_masks_from_scores,
    PruningMasks,
)
from smartfarmnet.utils.metrics import classification_metrics


@dataclass
class FederatedHistory:
    rounds: List[int]
    global_accuracy: List[float]
    global_rmse: List[float]


def _train_one_client(model: ViTTabular, X: np.ndarray, y: np.ndarray, epochs: int,
                      batch_size: int, lr: float, weight_decay: float, device: str) -> Dict[str, torch.Tensor]:
    model.train()
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

    # return state dict on CPU
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _evaluate(model: ViTTabular, X: np.ndarray, y: np.ndarray, device: str) -> Tuple[float, float]:
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X).to(device)
        logits = model(xb)
        proba = torch.softmax(logits, dim=-1).cpu().numpy()
        pred = proba.argmax(axis=1)
    rep = classification_metrics(y_true=y, y_pred=pred, y_proba=proba)
    return rep.accuracy, rep.rmse


def _fedavg(states: List[Dict[str, torch.Tensor]], weights: np.ndarray) -> Dict[str, torch.Tensor]:
    keys = states[0].keys()
    out: Dict[str, torch.Tensor] = {}
    w = torch.from_numpy(weights.astype(np.float32))
    for k in keys:
        stacked = torch.stack([s[k] for s in states], dim=0)
        out[k] = (stacked * w.view(-1, *([1] * (stacked.ndim - 1)))).sum(dim=0)
    return out


def _ecw_weights(nk: np.ndarray, sparsities: np.ndarray) -> np.ndarray:
    # Effective Contribution Weight (ECW) from the manuscript: nk * (1 - sk)
    w = nk * (1.0 - sparsities)
    w = np.maximum(w, 1e-12)
    return w / w.sum()


def run_federated_training(
    bundle: DatasetBundle,
    outdir: Path,
    num_clients: int = 20,
    rounds: int = 40,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    non_iid_alpha: float = 0.3,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dim_ff: int = 128,
    dropout: float = 0.1,
    head_prune_ratio: float = 0.5,
    ffn_prune_ratio: float = 0.5,
    aggregation_method: str = "pruned_ecw",  # fedavg | pruned_ecw
    device: str = "cpu",
) -> Tuple[ViTTabular, FederatedHistory, PruningMasks]:

    outdir.mkdir(parents=True, exist_ok=True)

    num_features = bundle.X_train.shape[1]
    num_classes = int(np.max(bundle.y_train)) + 1

    cfg = ViTTabularConfig(
        num_features=num_features,
        num_classes=num_classes,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dim_ff=dim_ff,
        dropout=dropout,
        task="classification",
    )

    global_model = ViTTabular(cfg).to(device)

    partitions = make_federated_partitions(bundle.X_train, bundle.y_train, num_clients=num_clients,
                                           alpha=non_iid_alpha, seed=42)

    nk = np.array([len(p) for p in partitions], dtype=np.float64)

    # Initial pruning mask synchronization after warmup (round 0)
    client_importances: List[Dict[str, torch.Tensor]] = []
    for k in range(num_clients):
        local = ViTTabular(cfg).to(device)
        local.load_state_dict(global_model.state_dict())
        imp = compute_importance(local)
        client_importances.append(imp)
    agg_imp = aggregate_importance(client_importances)
    masks = make_masks_from_scores(agg_imp["head_scores"], agg_imp["neuron_scores"],
                                   head_prune_ratio=head_prune_ratio, ffn_prune_ratio=ffn_prune_ratio)
    apply_masks(global_model, masks)

    hist = FederatedHistory(rounds=[], global_accuracy=[], global_rmse=[])

    for r in tqdm(range(1, rounds + 1), desc="Federated Rounds"):
        states: List[Dict[str, torch.Tensor]] = []
        sparsities: List[float] = []

        for k in range(num_clients):
            idx = partitions[k]
            Xk = bundle.X_train[idx]
            yk = bundle.y_train[idx]

            local = ViTTabular(cfg).to(device)
            local.load_state_dict(global_model.state_dict())
            apply_masks(local, masks)

            st = _train_one_client(local, Xk, yk, epochs=local_epochs, batch_size=batch_size,
                                   lr=lr, weight_decay=weight_decay, device=device)
            states.append(st)
            sparsities.append(masks.sparsity)

        if aggregation_method == "fedavg":
            w = nk / nk.sum()
        else:
            w = _ecw_weights(nk=nk, sparsities=np.array(sparsities, dtype=np.float64))

        new_state = _fedavg(states, weights=w)
        global_model.load_state_dict(new_state)
        apply_masks(global_model, masks)

        acc, rmse = _evaluate(global_model, bundle.X_test, bundle.y_test, device=device)
        hist.rounds.append(r)
        hist.global_accuracy.append(acc)
        hist.global_rmse.append(rmse)

    # Save model
    torch.save({"state_dict": global_model.state_dict(), "config": cfg.__dict__, "masks": {
        "head_masks": masks.head_masks, "neuron_masks": masks.neuron_masks,
    }}, outdir / "smartfarmnet_model.pt")

    return global_model, hist, masks
