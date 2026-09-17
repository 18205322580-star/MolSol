"""Paired, unit-aware bootstrap comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _metric(true: np.ndarray, pred: np.ndarray, name: str) -> float:
    if name == "RMSE":
        return float(np.sqrt(mean_squared_error(true, pred)))
    if name == "MAE":
        return float(mean_absolute_error(true, pred))
    if name == "R2":
        return float(r2_score(true, pred)) if len(np.unique(true)) > 1 else float("nan")
    raise ValueError(name)


def paired_bootstrap_difference(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    unit_column: str,
    metric: str = "RMSE",
    n_boot: int = 2000,
    seed: int = 20260916,
) -> dict[str, float | int | str]:
    """Return A-B on identical rows, resampling whole scientific units."""

    work = frame[[unit_column]].copy().reset_index(drop=True)
    work["true"] = np.asarray(y_true, dtype=float)
    work["a"] = np.asarray(pred_a, dtype=float)
    work["b"] = np.asarray(pred_b, dtype=float)
    work = work.dropna()
    units = np.asarray(sorted(work[unit_column].astype(str).unique()), dtype=object)
    if len(units) == 0:
        return {"metric": metric, "unit_column": unit_column, "n_units": 0, "point_difference_a_minus_b": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    grouped = {unit: group for unit, group in work.groupby(unit_column, sort=False)}
    point_a = _metric(work["true"].to_numpy(), work["a"].to_numpy(), metric)
    point_b = _metric(work["true"].to_numpy(), work["b"].to_numpy(), metric)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_boot):
        sampled_units = rng.choice(units, size=len(units), replace=True)
        sampled = pd.concat([grouped[unit] for unit in sampled_units], ignore_index=True)
        differences.append(_metric(sampled["true"].to_numpy(), sampled["a"].to_numpy(), metric) - _metric(sampled["true"].to_numpy(), sampled["b"].to_numpy(), metric))
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "metric": metric,
        "unit_column": unit_column,
        "n_units": int(len(units)),
        "point_a": point_a,
        "point_b": point_b,
        "point_difference_a_minus_b": point_a - point_b,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_boot": n_boot,
    }

