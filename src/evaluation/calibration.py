"""Uncertainty calibration metrics for ensemble predictions."""

from __future__ import annotations

import numpy as np


def calibration_summary(y_true, mean_prediction, std_prediction, z_values=(1.0, 1.96)) -> dict:
    true = np.asarray(y_true, dtype=float)
    mean = np.asarray(mean_prediction, dtype=float)
    std = np.maximum(np.asarray(std_prediction, dtype=float), 1e-12)
    error = np.abs(true - mean)
    result = {
        "n": int(len(true)),
        "sharpness_mean_std": float(np.mean(std)) if len(std) else float("nan"),
        "MAE": float(np.mean(error)) if len(error) else float("nan"),
    }
    for z in z_values:
        result[f"coverage_{z:g}sd"] = float(np.mean(error <= z * std)) if len(error) else float("nan")
    standardized = (true - mean) / std
    result["NLL_gaussian"] = float(np.mean(0.5 * standardized**2 + np.log(std))) if len(true) else float("nan")
    return result

