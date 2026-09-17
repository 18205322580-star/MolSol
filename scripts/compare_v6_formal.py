#!/usr/bin/env python3
"""Paired formal comparison of a V6 regression run against frozen V5."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, write_json
from src.evaluation.metrics import pairwise_solvent_preference, ranking_metrics, regression_metrics, screening_metrics, within_solute_metrics
from src.evaluation.similarity import top_k_regret
from src.evaluation.statistics import paired_bootstrap_difference


DEFAULT_V5 = ROOT / "results/v5_formal/F/catboost/20260916T135907Z-82e92df9"


def evaluate(frame: pd.DataFrame, true: np.ndarray, pred: np.ndarray) -> dict:
    result = regression_metrics(true, pred)
    result.update(within_solute_metrics(frame, true, pred))
    result.update(pairwise_solvent_preference(frame, true, pred))
    result.update(ranking_metrics(frame, true, pred))
    result.update(screening_metrics(frame, true, pred))
    result.update(top_k_regret(frame, true, pred, k=3))
    return result


def _group_rows(frame: pd.DataFrame, true: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    work = frame[["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]].copy().reset_index(drop=True)
    work["true"] = np.asarray(true, dtype=float)
    work["pred"] = np.asarray(pred, dtype=float)
    rows: list[dict] = []
    for (solute, temperature), group in work.groupby(["canonical_solute_smiles", "Temperature_K"], sort=False):
        valid = group.loc[np.isfinite(group["true"]) & np.isfinite(group["pred"])].copy()
        if len(valid) < 2:
            continue
        yt = valid["true"].to_numpy(dtype=float)
        yp = valid["pred"].to_numpy(dtype=float)
        true_centered = yt - yt.mean()
        pred_centered = yp - yp.mean()
        row = {
            "solute": str(solute),
            "within_sq": float(np.sum((true_centered - pred_centered) ** 2)),
            "within_abs": float(np.sum(np.abs(true_centered - pred_centered))),
            "within_n": len(yt),
            "pair03_correct": 0,
            "pair03_n": 0,
            "pair05_correct": 0,
            "pair05_n": 0,
            "top1": np.nan,
            "top3_regret": np.nan,
            "spearman": np.nan,
            "spearman_valid": 0.0,
        }
        for left, right in itertools.combinations(range(len(yt)), 2):
            delta = yt[left] - yt[right]
            correct = int(np.sign(delta) == np.sign(yp[left] - yp[right]))
            if abs(delta) >= 0.3:
                row["pair03_n"] += 1
                row["pair03_correct"] += correct
            if abs(delta) >= 0.5:
                row["pair05_n"] += 1
                row["pair05_correct"] += correct
        if len(yt) >= 5:
            order = np.argsort(-yp, kind="stable")
            row["top1"] = float(int(int(order[0]) == int(np.argmax(yt))))
            row["top3_regret"] = float(np.max(yt) - np.max(yt[order[:3]]))
            if np.unique(yt).size > 1 and np.unique(yp).size > 1:
                row["spearman"] = float(spearmanr(yt, yp).statistic)
                row["spearman_valid"] = float(np.isfinite(row["spearman"]))
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_groups(groups: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    n = groups["within_n"].sum()
    result["within_RMSE"] = float(np.sqrt(groups["within_sq"].sum() / n)) if n else np.nan
    result["within_MAE"] = float(groups["within_abs"].sum() / n) if n else np.nan
    for threshold in ("03", "05"):
        denominator = groups[f"pair{threshold}_n"].sum()
        result[f"pairwise_delta{threshold}"] = float(groups[f"pair{threshold}_correct"].sum() / denominator) if denominator else np.nan
    for key in ("top1", "top3_regret", "spearman"):
        values = groups[key].dropna().to_numpy(dtype=float)
        result[key] = float(values.mean()) if len(values) else np.nan
    return result


def _paired_group_bootstrap(frame: pd.DataFrame, true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, n_boot: int, seed: int) -> dict:
    a = _group_rows(frame, true, pred_a).rename(columns={column: f"a_{column}" for column in _group_rows(frame, true, pred_a).columns if column != "solute"})
    b = _group_rows(frame, true, pred_b).rename(columns={column: f"b_{column}" for column in _group_rows(frame, true, pred_b).columns if column != "solute"})
    # Use group-level records keyed by solute; no duplicated-solute rows are
    # passed to a group metric during bootstrap.
    a_units = {unit: group.reset_index(drop=True) for unit, group in a.groupby("solute", sort=False)}
    b_units = {unit: group.reset_index(drop=True) for unit, group in b.groupby("solute", sort=False)}
    units = np.asarray(sorted(set(a_units) & set(b_units)), dtype=object)
    if len(units) == 0:
        return {"n_units": 0, "n_boot": n_boot}
    rng = np.random.default_rng(seed)

    def summarize(sample: pd.DataFrame, prefix: str) -> dict[str, float]:
        columns = {
            "within_sq": f"{prefix}_within_sq", "within_abs": f"{prefix}_within_abs", "within_n": f"{prefix}_within_n",
            "pair03_correct": f"{prefix}_pair03_correct", "pair03_n": f"{prefix}_pair03_n",
            "pair05_correct": f"{prefix}_pair05_correct", "pair05_n": f"{prefix}_pair05_n",
            "top1": f"{prefix}_top1", "top3_regret": f"{prefix}_top3_regret", "spearman": f"{prefix}_spearman",
        }
        values = sample.rename(columns={column: short for short, column in columns.items()})
        return _summarize_groups(values)

    point_a = summarize(pd.concat([a_units[unit] for unit in units], ignore_index=True), "a")
    point_b = summarize(pd.concat([b_units[unit] for unit in units], ignore_index=True), "b")
    keys = ("within_RMSE", "within_MAE", "pairwise_delta03", "pairwise_delta05", "top1", "top3_regret", "spearman")
    samples = {key: [] for key in keys}
    for _ in range(n_boot):
        chosen = rng.choice(units, size=len(units), replace=True)
        sample_a = pd.concat([a_units[unit] for unit in chosen], ignore_index=True)
        sample_b = pd.concat([b_units[unit] for unit in chosen], ignore_index=True)
        sum_a = summarize(sample_a, "a")
        sum_b = summarize(sample_b, "b")
        for key in keys:
            samples[key].append(sum_a[key] - sum_b[key])
    result: dict[str, float | int] = {"n_units": int(len(units)), "n_boot": n_boot}
    for key in keys:
        values = np.asarray(samples[key], dtype=float)
        values = values[np.isfinite(values)]
        result[f"{key}_point_v6_minus_v5"] = float(point_a[key] - point_b[key])
        result[f"{key}_ci95_low"] = float(np.quantile(values, 0.025)) if len(values) else np.nan
        result[f"{key}_ci95_high"] = float(np.quantile(values, 0.975)) if len(values) else np.nan
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-run", type=Path, required=True)
    parser.add_argument("--v5-run", type=Path, default=DEFAULT_V5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "v6")
    args = parser.parse_args()
    v6 = pd.read_csv(args.v6_run / "predictions.csv")
    v5 = pd.read_csv(args.v5_run / "predictions.csv")
    if set(v6["sample_id"]) != set(v5["sample_id"]):
        raise ValueError("V5 and V6 prediction rows differ; paired comparison is forbidden")
    merged = v6.merge(v5, on="sample_id", suffixes=("_v6", "_v5"), validate="one_to_one")
    if not np.allclose(merged["true_target_v6"], merged["true_target_v5"], equal_nan=False):
        raise ValueError("V5 and V6 true labels differ")
    full = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    full = full.loc[full["model_eligible"]].reset_index(drop=True)
    by_id = full.set_index("sample_id")
    eval_frame = by_id.loc[merged["sample_id"].astype(str)].reset_index()
    true = merged["true_target_v6"].to_numpy(dtype=float)
    pred_v6 = merged["predicted_target_v6"].to_numpy(dtype=float)
    pred_v5 = merged["predicted_target_v5"].to_numpy(dtype=float)
    metrics_v6 = evaluate(eval_frame, true, pred_v6)
    metrics_v5 = evaluate(eval_frame, true, pred_v5)
    comparisons = {
        "RMSE": paired_bootstrap_difference(eval_frame.assign(solute=eval_frame["canonical_solute_smiles"]), true, pred_v6, pred_v5, unit_column="solute", metric="RMSE", n_boot=args.n_boot),
        "MAE": paired_bootstrap_difference(eval_frame.assign(solute=eval_frame["canonical_solute_smiles"]), true, pred_v6, pred_v5, unit_column="solute", metric="MAE", n_boot=args.n_boot),
        "R2": paired_bootstrap_difference(eval_frame.assign(solute=eval_frame["canonical_solute_smiles"]), true, pred_v6, pred_v5, unit_column="solute", metric="R2", n_boot=args.n_boot),
    }
    comparisons["ranking_and_within"] = _paired_group_bootstrap(eval_frame, true, pred_v6, pred_v5, n_boot=args.n_boot, seed=20260916)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "v6_run": str(args.v6_run),
        "v5_run": str(args.v5_run),
        "n_rows": len(merged),
        "metrics_v6": metrics_v6,
        "metrics_v5": metrics_v5,
        "comparisons_v6_minus_v5": comparisons,
    }
    write_json(args.output_dir / "formal_comparison_vs_v5.json", result)
    v6_rmse = float(metrics_v6["RMSE"])
    v5_rmse = float(metrics_v5["RMSE"])
    rmse_diff = float(comparisons["RMSE"]["point_difference_a_minus_b"])
    rmse_ci_high = float(comparisons["RMSE"]["ci95_high"])
    improvement = v5_rmse - v6_rmse
    hpo_pass = bool(improvement > 0 and (improvement >= 0.005 or rmse_ci_high < 0.0))
    gate = {
        "status": "HPO PASS" if hpo_pass else "HPO NO MATERIAL GAIN",
        "rule": "no improvement or improvement <0.005 without CI support => HPO NO MATERIAL GAIN",
        "v5_RMSE": v5_rmse,
        "v6_RMSE": v6_rmse,
        "rmse_improvement_v5_minus_v6": improvement,
        "rmse_difference_v6_minus_v5": rmse_diff,
        "rmse_ci95_v6_minus_v5": [float(comparisons["RMSE"]["ci95_low"]), rmse_ci_high],
        "retain_v5_parameters_if_no_gain": not hpo_pass,
        "hpo_pass": hpo_pass,
    }
    write_json(args.output_dir / "hpo_gate.json", gate)
    print(json.dumps({"gate": gate, "v6": {"RMSE": v6_rmse, "MAE": metrics_v6["MAE"], "R2": metrics_v6["R2"]}, "v5": {"RMSE": v5_rmse, "MAE": metrics_v5["MAE"], "R2": metrics_v5["R2"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
