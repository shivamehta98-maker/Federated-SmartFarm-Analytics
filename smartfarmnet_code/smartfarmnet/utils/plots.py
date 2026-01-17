from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def save_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], outpath: Path, title: str = "Confusion Matrix") -> None:
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def save_accuracy_over_rounds(rounds: Sequence[int], series: Dict[str, Sequence[float]], outpath: Path, title: str = "Accuracy over Communication Rounds") -> None:
    fig = plt.figure()
    for name, vals in series.items():
        plt.plot(list(rounds), list(vals), label=name)
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def save_bar(values: Dict[str, float], outpath: Path, title: str, ylabel: str) -> None:
    fig = plt.figure()
    labels = list(values.keys())
    vals = list(values.values())
    plt.bar(labels, vals)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def save_roc_pr_curves(y_true: np.ndarray, y_proba: np.ndarray, out_roc: Path, out_pr: Path) -> None:
    # Binary or multiclass OVR via sklearn displays
    fig = plt.figure()
    RocCurveDisplay.from_predictions(y_true, y_proba[:, 1] if y_proba.ndim == 2 and y_proba.shape[1] > 1 else y_proba)
    plt.tight_layout()
    out_roc.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_roc, dpi=200)
    plt.close(fig)

    fig = plt.figure()
    PrecisionRecallDisplay.from_predictions(y_true, y_proba[:, 1] if y_proba.ndim == 2 and y_proba.shape[1] > 1 else y_proba)
    plt.tight_layout()
    out_pr.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pr, dpi=200)
    plt.close(fig)
