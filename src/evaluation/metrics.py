"""Metrics aligned with solubility screening rather than only global R2."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import kendalltau, spearmanr


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float | int]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    valid = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[valid], pred[valid]
    result: dict[str, float | int] = {"n": int(len(true))}
    if len(true) == 0:
        return {**result, "R2": float("nan"), "RMSE": float("nan"), "MAE": float("nan")}
    result["R2"] = float(r2_score(true, pred)) if len(true) >= 2 else float("nan")
    result["RMSE"] = float(np.sqrt(mean_squared_error(true, pred)))
    result["MAE"] = float(mean_absolute_error(true, pred))
    return result


def _group_records(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, keys: list[str]):
    work = frame[keys].copy().reset_index(drop=True)
    work["_true"] = y_true
    work["_pred"] = y_pred
    work = work.loc[np.isfinite(work["_true"]) & np.isfinite(work["_pred"])]
    return work.groupby(keys, dropna=False, sort=False)


def within_solute_metrics(frame: pd.DataFrame, y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float | int]:
    """Measure solvent effects after centering within each solute-temperature group."""

    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    groups = _group_records(frame, true, pred, ["canonical_solute_smiles", "Temperature_K"])
    centered_true: list[float] = []
    centered_pred: list[float] = []
    n_groups = 0
    for _, group in groups:
        if len(group) < 2:
            continue
        n_groups += 1
        centered_true.extend((group["_true"] - group["_true"].mean()).tolist())
        centered_pred.extend((group["_pred"] - group["_pred"].mean()).tolist())
    metrics = regression_metrics(centered_true, centered_pred)
    return {
        "within_solute_group_count": n_groups,
        "within_solute_sample_count": metrics["n"],
        "within_solute_R2": metrics["R2"],
        "within_solute_RMSE": metrics["RMSE"],
        "within_solute_MAE": metrics["MAE"],
        "within_solute_solvent_R2": metrics["R2"],
        "within_solute_solvent_RMSE": metrics["RMSE"],
        "within_solute_solvent_MAE": metrics["MAE"],
    }


def pairwise_solvent_preference(
    frame: pd.DataFrame,
    y_true: Iterable[float],
    y_pred: Iterable[float],
    thresholds: tuple[float, ...] = (0.3, 0.5),
) -> dict[str, float | int]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    groups = _group_records(frame, true, pred, ["canonical_solute_smiles", "Temperature_K"])
    correct: dict[str, int] = {"all": 0}
    counts: dict[str, int] = {"all": 0}
    for threshold in thresholds:
        correct[f"{threshold:g}"] = 0
        counts[f"{threshold:g}"] = 0
    group_count = 0
    for _, group in groups:
        if len(group) < 2:
            continue
        group_count += 1
        true_values = group["_true"].to_numpy(dtype=float)
        pred_values = group["_pred"].to_numpy(dtype=float)
        for left, right in combinations(range(len(group)), 2):
            dt = float(true_values[left] - true_values[right])
            dp = float(pred_values[left] - pred_values[right])
            # Exact ties are counted as correct only when both values tie.
            is_correct = bool(np.sign(dt) == np.sign(dp))
            counts["all"] += 1
            correct["all"] += int(is_correct)
            for threshold in thresholds:
                if abs(dt) >= threshold:
                    key = f"{threshold:g}"
                    counts[key] += 1
                    correct[key] += int(is_correct)
    result: dict[str, float | int] = {"pairwise_group_count": group_count}
    for key, n in counts.items():
        result[f"pair_count_delta{key}" if key != "all" else "pair_count_all"] = n
        result[f"pairwise_accuracy_delta{key}" if key != "all" else "pairwise_accuracy_all"] = (
            correct[key] / n if n else float("nan")
        )
        if key == "0.3":
            result["pair_count_delta03"] = n
            result["pairwise_accuracy_delta03"] = correct[key] / n if n else float("nan")
        if key == "0.5":
            result["pair_count_delta05"] = n
            result["pairwise_accuracy_delta05"] = correct[key] / n if n else float("nan")
    return result


def ranking_metrics(
    frame: pd.DataFrame,
    y_true: Iterable[float],
    y_pred: Iterable[float],
    thresholds: tuple[int, ...] = (3, 5, 8),
) -> dict[str, float | int]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    groups = _group_records(frame, true, pred, ["canonical_solute_smiles", "Temperature_K"])
    result: dict[str, float | int] = {}
    by_threshold = {
        minimum: {"s": [], "k": [], "n_samples": 0, "counts": []} for minimum in thresholds
    }
    for _, group in groups:
        if group["_true"].nunique() > 1 and group["_pred"].nunique() > 1:
            s = spearmanr(group["_true"], group["_pred"]).statistic
            k = kendalltau(group["_true"], group["_pred"]).statistic
        else:
            s, k = np.nan, np.nan
        for minimum, values in by_threshold.items():
            if len(group) < minimum:
                continue
            if np.isfinite(s):
                values["s"].append(float(s))
            if np.isfinite(k):
                values["k"].append(float(k))
            values["n_samples"] += len(group)
            values["counts"].append(len(group))
    for minimum, values in by_threshold.items():
        suffix = f"candidate_ge{minimum}"
        result[f"{suffix}_n_groups"] = len(values["counts"])
        result[f"{suffix}_n_samples"] = values["n_samples"]
        result[f"{suffix}_median_candidate_count"] = float(np.median(values["counts"])) if values["counts"] else float("nan")
        result[f"{suffix}_Spearman"] = float(np.mean(values["s"])) if values["s"] else float("nan")
        result[f"{suffix}_Kendall"] = float(np.mean(values["k"])) if values["k"] else float("nan")
    return result


def _ndcg(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return float("nan")
    relevance = y_true - np.min(y_true)
    gains = np.maximum(0.0, np.power(2.0, relevance) - 1.0)
    pred_order = np.argsort(-y_pred)
    ideal_order = np.argsort(-y_true)
    discount = 1.0 / np.log2(np.arange(2, min(k, len(y_true)) + 2))
    dcg = float(np.sum(gains[pred_order[:k]] * discount[: len(pred_order[:k])]))
    ideal = float(np.sum(gains[ideal_order[:k]] * discount[: len(ideal_order[:k])]))
    return dcg / ideal if ideal > 0 else 1.0


def screening_metrics(
    frame: pd.DataFrame,
    y_true: Iterable[float],
    y_pred: Iterable[float],
    min_candidates: int = 5,
) -> dict[str, float | int]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    groups = _group_records(frame, true, pred, ["canonical_solute_smiles", "Temperature_K"])
    top1 = 0
    regrets: list[float] = []
    ndcg3: list[float] = []
    ndcg5: list[float] = []
    counts: list[int] = []
    for _, group in groups:
        if len(group) < min_candidates:
            continue
        yt = group["_true"].to_numpy(dtype=float)
        yp = group["_pred"].to_numpy(dtype=float)
        predicted_best = int(np.argmax(yp))
        actual_best = int(np.argmax(yt))
        top1 += int(predicted_best == actual_best)
        regrets.append(float(np.max(yt) - yt[predicted_best]))
        ndcg3.append(_ndcg(yt, yp, 3))
        ndcg5.append(_ndcg(yt, yp, 5))
        counts.append(len(group))
    return {
        "screening_n_groups": len(counts),
        "screening_n_samples": int(sum(counts)),
        "screening_median_candidate_count": float(np.median(counts)) if counts else float("nan"),
        "top1_accuracy": top1 / len(counts) if counts else float("nan"),
        "mean_regret": float(np.mean(regrets)) if regrets else float("nan"),
        "median_regret": float(np.median(regrets)) if regrets else float("nan"),
        "P90_regret": float(np.quantile(regrets, 0.9)) if regrets else float("nan"),
        "NDCG@3": float(np.mean(ndcg3)) if ndcg3 else float("nan"),
        "NDCG@5": float(np.mean(ndcg5)) if ndcg5 else float("nan"),
    }
