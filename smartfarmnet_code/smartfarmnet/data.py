from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    class_names: List[str]


def load_or_synthesize_csv(path: Optional[str] = None,
                           seed: int = 42,
                           n_samples: int = 50000,
                           n_features: int = 12,
                           n_classes: int = 5) -> Tuple[pd.DataFrame, str]:
    """Load Kaggle CSV if provided; otherwise create a synthetic proxy dataset.

    The paper uses a Kaggle crop yield dataset. This repo cannot download Kaggle
    files automatically (credentials needed), so this function supports:
      - local CSV path
      - deterministic synthetic data for runnable demos

    Expected CSV format (flexible):
      - one target column named like: 'yield', 'Yield', 'label', 'class'
      - remaining numeric columns are used as features
    """
    rng = np.random.default_rng(seed)
    if path and Path(path).exists():
        df = pd.read_csv(path)
        return df, "csv"

    # Synthetic proxy: correlated features + non-IID-friendly label structure
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    w = rng.normal(size=(n_features, n_classes)).astype(np.float32)
    logits = X @ w + 0.5 * rng.normal(size=(n_samples, n_classes)).astype(np.float32)
    y = np.argmax(logits, axis=1).astype(np.int64)

    cols = [f"f{i+1}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["yield_class"] = y
    return df, "synthetic"


def preprocess_tabular(df: pd.DataFrame, seed: int = 42,
                       test_size: float = 0.2, val_size: float = 0.1) -> DatasetBundle:
    # Identify target
    candidate_targets = [c for c in df.columns if c.lower() in {"yield", "yield_class", "label", "class", "target"}]
    if not candidate_targets:
        raise ValueError(
            "Could not find a target column. Expected one of: yield, yield_class, label, class, target"
        )
    target_col = candidate_targets[0]

    # Keep numeric features only
    feature_df = df.drop(columns=[target_col])
    feature_df = feature_df.select_dtypes(include=["number"]).copy()
    if feature_df.shape[1] < 2:
        raise ValueError("Need at least 2 numeric feature columns.")

    X = feature_df.values.astype(np.float32)
    y = df[target_col].values

    # If regression target, bin into 5 classes for classification baseline
    if y.dtype.kind in {"f"}:
        y = pd.qcut(y, q=5, labels=False, duplicates="drop").astype(np.int64)
    else:
        y = y.astype(np.int64)

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=1 - (val_size / test_size), random_state=seed, stratify=y_tmp)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    num_classes = int(np.max(y_train)) + 1
    class_names = [f"C{i}" for i in range(num_classes)]

    return DatasetBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(feature_df.columns),
        class_names=class_names,
    )


def make_federated_partitions(X: np.ndarray, y: np.ndarray, num_clients: int = 20,
                              alpha: float = 0.3, seed: int = 42) -> List[np.ndarray]:
    """Non-IID partitioning via Dirichlet over labels.

    Returns list of index arrays per client.
    Smaller alpha => more skew.
    """
    rng = np.random.default_rng(seed)
    num_classes = int(np.max(y)) + 1
    idx_by_class = [np.where(y == c)[0] for c in range(num_classes)]

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idxs = idx_by_class[c]
        rng.shuffle(idxs)
        proportions = rng.dirichlet([alpha] * num_clients)
        counts = (proportions * len(idxs)).astype(int)
        # fix rounding
        diff = len(idxs) - counts.sum()
        for i in rng.choice(num_clients, size=abs(diff), replace=True):
            counts[i] += 1 if diff > 0 else -1
        start = 0
        for k in range(num_clients):
            end = start + counts[k]
            client_indices[k].extend(idxs[start:end].tolist())
            start = end

    return [np.array(sorted(ci), dtype=np.int64) for ci in client_indices]
