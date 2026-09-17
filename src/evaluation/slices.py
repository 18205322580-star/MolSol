"""Error slices with thresholds fitted on training data only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def train_quantile_edges(values: pd.Series, n_bins: int = 4) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(numeric, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def error_slice_table(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    value_column: str,
    n_bins: int = 4,
) -> pd.DataFrame:
    edges = train_quantile_edges(train_frame[value_column], n_bins)
    labels = [f"bin_{i}" for i in range(len(edges) - 1)]
    work = test_frame[["sample_id", value_column]].copy()
    work["true"] = y_true
    work["pred"] = y_pred
    work["absolute_error"] = np.abs(y_true - y_pred)
    work["slice"] = pd.cut(pd.to_numeric(work[value_column], errors="coerce"), bins=edges, labels=labels, include_lowest=True, right=False)
    return work.groupby("slice", observed=False).agg(
        n=("sample_id", "size"),
        RMSE=("absolute_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        MAE=("absolute_error", "mean"),
    ).reset_index()

