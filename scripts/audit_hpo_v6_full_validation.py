#!/usr/bin/env python3
"""Re-score the completed V6 HPO trials on the uncapped inner validation set.

The search itself used a deterministic, target-free row cap to stay CPU
tractable.  This audit keeps the same inner-train cap but evaluates every
completed trial on all inner-validation rows, restoring the >=5-candidate
screening metrics required for selection.  It still never reads an outer-test
row for features or targets.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash
from src.evaluation.metrics import pairwise_solvent_preference, ranking_metrics, regression_metrics, screening_metrics
from src.evaluation.provenance import make_provenance, write_provenance
from src.evaluation.similarity import top_k_regret
from src.training.v6_common import V6_FEATURE_SET, V6_SEED, base_feature_matrices, cap_rows_per_group, feature_schema_hash, frame_ids_hash, inner_group_split, load_feature_caches, load_model_frame


def metrics(frame: pd.DataFrame, true: np.ndarray, pred: np.ndarray) -> dict:
    result = regression_metrics(true, pred)
    result.update(pairwise_solvent_preference(frame, true, pred))
    result.update(ranking_metrics(frame, true, pred))
    result.update(screening_metrics(frame, true, pred))
    result.update(top_k_regret(frame, true, pred, k=3))
    return {
        "RMSE": result["RMSE"], "MAE": result["MAE"], "R2": result["R2"],
        "pairwise_delta05": result["pairwise_accuracy_delta05"],
        "Spearman_ge5": result["candidate_ge5_Spearman"],
        "top1_accuracy": result["top1_accuracy"],
        "top3_mean_regret": result["top3_mean_regret"],
        "top3_median_regret": result["top3_median_regret"],
        "top3_P90_regret": result["top3_P90_regret"],
        "screening_n_groups": result["screening_n_groups"],
        "n": result["n"],
    }


def model(params: dict, seed: int, n_jobs: int) -> CatBoostRegressor:
    params = dict(params)
    for key in ("depth", "iterations", "border_count"):
        params[key] = int(params[key])
    return CatBoostRegressor(**params, loss_function="RMSE", eval_metric="RMSE", random_seed=seed, thread_count=n_jobs, verbose=False, allow_writing_files=False, od_type="Iter", od_wait=100)


def trial_params(row: pd.Series) -> dict:
    return {
        "depth": int(row["param_depth"]),
        "learning_rate": float(row["param_learning_rate"]),
        "iterations": int(row["param_iterations"]),
        "l2_leaf_reg": float(row["param_l2_leaf_reg"]),
        "random_strength": float(row["param_random_strength"]),
        "bagging_temperature": float(row["param_bagging_temperature"]),
        "rsm": float(row["param_rsm"]),
        "border_count": int(row["param_border_count"]),
    }


def selection_key(row: dict) -> tuple:
    def val(key: str, fallback: float) -> float:
        value = float(row.get(key, np.nan))
        return value if np.isfinite(value) else fallback
    return (val("RMSE", np.inf), val("top3_mean_regret", np.inf), -val("pairwise_delta05", -np.inf), -val("Spearman_ge5", -np.inf))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    run = Path(args.run_dir)
    if not (run / "trials.csv").is_file():
        raise FileNotFoundError(run / "trials.csv")
    frame = load_model_frame()
    manifest = read_json(SPLITS_DIR / "development_cold_solute_fold0.json")
    indices = fold_indices(frame, manifest, 0, verify=False)
    outer_train = frame.iloc[indices["train"]].reset_index(drop=True)
    inner_train_idx, inner_validation_idx = inner_group_split(outer_train, seed=V6_SEED)
    inner_train_full = outer_train.iloc[inner_train_idx].reset_index(drop=True)
    inner_validation = outer_train.iloc[inner_validation_idx].reset_index(drop=True)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cap = int(config.get("max_rows_per_solute", 8))
    inner_train = cap_rows_per_group(inner_train_full, max_rows=cap)
    caches = load_feature_caches(V6_FEATURE_SET)
    x_train, x_validation, names, feature_filter, temperature_stats = base_feature_matrices(inner_train, inner_validation, feature_set=V6_FEATURE_SET, caches=caches)
    y_train = inner_train["log10_mole_fraction"].to_numpy(dtype=float)
    y_validation = inner_validation["log10_mole_fraction"].to_numpy(dtype=float)
    trials = pd.read_csv(run / "trials.csv")
    trials = trials.loc[trials["state"].eq("COMPLETE")].sort_values("number")
    if len(trials) < 40:
        raise RuntimeError(f"expected 40 completed trials, found {len(trials)}")
    rows: list[dict] = []
    for _, trial in trials.iterrows():
        params = trial_params(trial)
        fitted = model(params, V6_SEED, args.n_jobs)
        fitted.fit(x_train, y_train, eval_set=(x_validation, y_validation), use_best_model=True)
        pred = np.asarray(fitted.predict(x_validation), dtype=float)
        row = {"number": int(trial["number"]), **params, "best_iteration": int(fitted.get_best_iteration()), **metrics(inner_validation, y_validation, pred)}
        rows.append(row)
        del fitted, pred
        gc.collect()
        print(json.dumps({"number": row["number"], "RMSE": row["RMSE"], "top3_mean_regret": row["top3_mean_regret"]}))
    table = pd.DataFrame(rows).sort_values("number")
    table.to_csv(run / "trials_full_validation.csv", index=False)
    ordered = sorted(rows, key=selection_key)
    best = ordered[0]
    top3 = ordered[:3]
    stability_rows: list[dict] = []
    for rank, candidate in enumerate(top3, start=1):
        params = {key: candidate[key] for key in ("depth", "learning_rate", "iterations", "l2_leaf_reg", "random_strength", "bagging_temperature", "rsm", "border_count")}
        for seed in (V6_SEED + 1, V6_SEED + 2, V6_SEED + 3):
            fitted = model(params, seed, args.n_jobs)
            fitted.fit(x_train, y_train, eval_set=(x_validation, y_validation), use_best_model=True)
            pred = np.asarray(fitted.predict(x_validation), dtype=float)
            stability_rows.append({"trial_number": int(candidate["number"]), "trial_rank_by_full_validation": rank, "seed": seed, "best_iteration": int(fitted.get_best_iteration()), **metrics(inner_validation, y_validation, pred)})
            del fitted, pred
            gc.collect()
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(run / "stability_full_validation.csv", index=False)
    summaries = []
    for number, group in stability.groupby("trial_number", sort=False):
        candidate = next(row for row in top3 if int(row["number"]) == int(number))
        summaries.append({"trial_number": int(number), "params": {key: candidate[key] for key in ("depth", "learning_rate", "iterations", "l2_leaf_reg", "random_strength", "bagging_temperature", "rsm", "border_count")}, "RMSE_mean": float(group["RMSE"].mean()), "RMSE_std": float(group["RMSE"].std(ddof=1)), "MAE_mean": float(group["MAE"].mean()), "pairwise_delta05_mean": float(group["pairwise_delta05"].mean()), "Spearman_ge5_mean": float(group["Spearman_ge5"].mean()), "top1_accuracy_mean": float(group["top1_accuracy"].mean()), "top3_mean_regret_mean": float(group["top3_mean_regret"].mean())})
    best_rmse = min(row["RMSE_mean"] for row in summaries)
    near = [row for row in summaries if row["RMSE_mean"] <= best_rmse + 0.005]
    frozen = sorted(near, key=lambda row: (row["top3_mean_regret_mean"], -row["pairwise_delta05_mean"], -row["Spearman_ge5_mean"], row["RMSE_mean"], row["RMSE_std"]))[0]
    write_json(run / "stability_full_validation_summary.json", {"candidates": summaries, "selection": frozen})
    write_json(run / "frozen_params_initial_cap8.json", json.loads((run / "frozen_params.json").read_text(encoding="utf-8")))
    write_json(run / "frozen_params.json", frozen["params"])
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["full_inner_validation_audit"] = {
        "status": "COMPLETE",
        "n_trials": len(rows),
        "validation_rows": len(inner_validation),
        "validation_solutes": int(inner_validation["solute_id"].nunique()),
        "validation_groups_ge5": int((inner_validation.groupby(["canonical_solute_smiles", "Temperature_K"]).size() >= 5).sum()),
        "trial_table": str(run / "trials_full_validation.csv"),
        "stability_table": str(run / "stability_full_validation.csv"),
        "frozen_params_source": "full_inner_validation_stability",
        "best_trial_number": int(best["number"]),
        "best_validation_RMSE": float(best["RMSE"]),
        "frozen_params": frozen["params"],
        "outer_test_used": False,
    }
    summary["frozen_params"] = frozen["params"]
    summary["frozen_trial_number"] = frozen["trial_number"]
    write_json(summary_path, summary)
    write_provenance(run / "provenance.json", {**make_provenance(ROOT, config={"full_inner_validation_audit": True, "row_cap_per_solute": cap}, dataset_hash=processed_hash(frame), split_manifest_hash=manifest["manifest_hash"], seed=V6_SEED, model_parameters={"model": "CatBoostRegressor", "outer_test_used": False}), "feature_schema_hash": feature_schema_hash(feature_filter)})
    print(json.dumps({"run": str(run), "n_trials": len(rows), "best_trial": int(best["number"]), "frozen": frozen}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
