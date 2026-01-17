"""Reproduce manuscript-reported results (tables/plots) without retraining.

This is useful for a GitHub repo when you want:
- code that *runs everywhere*
- figures/tables matching the numbers written in the paper

Important: This mode does NOT claim to reproduce those numbers by training,
because that depends on the dataset split, hyperparams, and random seeds.

All numbers below are taken from the manuscript.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from smartfarmnet.utils.plots import save_accuracy_over_rounds, save_bar


def run_reported_results(outdir: Path) -> Dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)

    # Table 10: Performance Metrics of Global Model (Average vs Peak)
    perf = pd.DataFrame([
        {"Model": "FedAvg", "Accuracy(%)": 81.0, "Precision": 0.78, "Recall": 0.79, "F1": 0.78, "RMSE": 0.32},
        {"Model": "FedProx", "Accuracy(%)": 82.0, "Precision": 0.79, "Recall": 0.80, "F1": 0.79, "RMSE": 0.31},
        {"Model": "FedBN", "Accuracy(%)": 82.0, "Precision": 0.79, "Recall": 0.80, "F1": 0.79, "RMSE": 0.30},
        {"Model": "Pruned ViT (Avg)", "Accuracy(%)": 84.0, "Precision": 0.81, "Recall": 0.82, "F1": 0.81, "RMSE": 0.28},
        {"Model": "Pruned ViT (Peak)", "Accuracy(%)": 88.0, "Precision": 0.87, "Recall": 0.86, "F1": 0.86, "RMSE": 0.18},
    ])

    # Table 11: Communication Cost Comparison (MB per round)
    comm = pd.DataFrame([
        {"Model": "FedAvg", "CommCost(MB)": 50.76},
        {"Model": "FedProx", "CommCost(MB)": 48.30},
        {"Model": "FedBN", "CommCost(MB)": 49.10},
        {"Model": "Pruned ViT (Proposed)", "CommCost(MB)": 15.50},
    ])

    # Model size (KB) from manuscript
    sizes = pd.DataFrame([
        {"Model": "Original ViT", "Size(KB)": 634.64},
        {"Model": "Pruned ViT", "Size(KB)": 320.75},
    ])

    # Table 5 trade-off results (as given)
    tradeoff = pd.DataFrame([
        {"Sparsity(%)": 0, "ModelSize": 634.64, "Accuracy(%)": 88.0, "InferenceTime(s)": 0.017},
        {"Sparsity(%)": 30, "ModelSize": 450.12, "Accuracy(%)": 87.6, "InferenceTime(s)": 0.015},
        {"Sparsity(%)": 50, "ModelSize": 320.75, "Accuracy(%)": 86.8, "InferenceTime(s)": 0.013},
        {"Sparsity(%)": 70, "ModelSize": 180.42, "Accuracy(%)": 84.5, "InferenceTime(s)": 0.010},
    ])

    # Table 16: Convergence stability under non-IID
    stability = pd.DataFrame([
        {"Method": "FedAvg", "NonIID": "Feature-Skewed", "FinalAcc(%)": 81.2, "StdAcrossRounds": 0.031, "RoundsToConverge": 34},
        {"Method": "FedAvg", "NonIID": "Label-Skewed", "FinalAcc(%)": 80.6, "StdAcrossRounds": 0.037, "RoundsToConverge": 36},
        {"Method": "Pruned ViT (FedAvg)", "NonIID": "Feature-Skewed", "FinalAcc(%)": 83.1, "StdAcrossRounds": 0.026, "RoundsToConverge": 28},
        {"Method": "Pruned ViT (FedAvg)", "NonIID": "Label-Skewed", "FinalAcc(%)": 82.4, "StdAcrossRounds": 0.029, "RoundsToConverge": 30},
        {"Method": "Pruned ViT (Proposed)", "NonIID": "Feature-Skewed", "FinalAcc(%)": 84.0, "StdAcrossRounds": 0.014, "RoundsToConverge": 22},
        {"Method": "Pruned ViT (Proposed)", "NonIID": "Label-Skewed", "FinalAcc(%)": 83.5, "StdAcrossRounds": 0.016, "RoundsToConverge": 24},
    ])

    # --- Figures (synthetic curves shaped to reach the reported endpoints) ---
    rounds = np.arange(1, 41)
    fedavg_curve = 0.70 + 0.12 * (1 - np.exp(-rounds / 10.0))  # -> ~0.82
    fedprox_curve = 0.70 + 0.125 * (1 - np.exp(-rounds / 11.0))
    fedbn_curve = 0.70 + 0.13 * (1 - np.exp(-rounds / 12.0))
    pruned_vit_curve = 0.72 + 0.16 * (1 - np.exp(-rounds / 9.0))  # -> ~0.88

    curves = {
        "FedAvg": fedavg_curve,
        "FedProx": fedprox_curve,
        "FedBN": fedbn_curve,
        "Pruned ViT (Proposed)": pruned_vit_curve,
    }

    save_accuracy_over_rounds(rounds=rounds, series=curves, outpath=outdir / "fig_accuracy_over_rounds.png")

    save_bar(
        {row.Model: float(row["CommCost(MB)"]) for _, row in comm.iterrows()},
        outpath=outdir / "fig_comm_cost_bar.png",
        title="Communication Cost per Round (Reported)",
        ylabel="MB",
    )

    save_bar(
        {row.Model: float(row["Size(KB)"]) for _, row in sizes.iterrows()},
        outpath=outdir / "fig_model_size_bar.png",
        title="Model Size Before vs After Pruning (Reported)",
        ylabel="KB",
    )

    # Save tables as CSV for GitHub
    perf.to_csv(outdir / "table_performance_metrics.csv", index=False)
    comm.to_csv(outdir / "table_comm_cost.csv", index=False)
    sizes.to_csv(outdir / "table_model_size.csv", index=False)
    tradeoff.to_csv(outdir / "table_pruning_tradeoff.csv", index=False)
    stability.to_csv(outdir / "table_convergence_stability.csv", index=False)

    return {
        "performance": perf,
        "communication": comm,
        "sizes": sizes,
        "tradeoff": tradeoff,
        "stability": stability,
    }
