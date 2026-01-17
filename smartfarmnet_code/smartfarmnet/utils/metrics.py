from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    mean_squared_error,
)


@dataclass
class ClassificationReport:
    accuracy: float
    precision: float
    recall: float
    f1: float
    rmse: float


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> ClassificationReport:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return ClassificationReport(acc, float(p), float(r), float(f1), rmse)


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)


def compute_roc_pr_auc(y_true: np.ndarray, y_proba: np.ndarray, num_classes: int) -> Dict[str, float]:
    # One-vs-rest AUCs; macro average
    y_true_ovr = np.eye(num_classes)[y_true]
    roc_auc = roc_auc_score(y_true_ovr, y_proba, average="macro", multi_class="ovr")
    pr_auc = average_precision_score(y_true_ovr, y_proba, average="macro")
    return {"roc_auc_macro": float(roc_auc), "pr_auc_macro": float(pr_auc)}
