#!/usr/bin/env python3
"""Complete V6 CatBoost HPO on an inner, cold-solute validation split.

The outer test rows are never materialized by this script.  A deterministic
per-solute row cap is used only to make the required 40-trial search
CPU-completable; every inner solute group remains represented.  Formal
five-fold runs use the complete data and the frozen parameter set.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash, verify_manifest
from src.evaluation.metrics import (
    pairwise_solvent_preference,
    ranking_metrics,
    regression_metrics,
    screening_metrics,
)
from src.evaluation.provenance import make_provenance, write_provenance
from src.evaluation.similarity import top_k_regret
from src.training.v6_common import (
    V6_FEATURE_SET,
    V6_SEED,
    base_feature_matrices,
    cap_rows_per_group,
    feature_schema_hash,
    frame_ids_hash,
    inner_group_split,
    load_feature_caches,
    load_model_frame,
    sample_ids_hash,
)


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def trial_metrics(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    result: dict[str, float | int] = {}
    result.update(regression_metrics(y_true, y_pred))
    result.update(pairwise_solvent_preference(frame, y_true, y_pred))
    result.update(ranking_metrics(frame, y_true, y_pred))
    result.update(screening_metrics(frame, y_true, y_pred))
    result.update(top_k_regret(frame, y_true, y_pred, k=3))
    return {
        "RMSE": result["RMSE"],
        "MAE": result["MAE"],
        "R2": result["R2"],
        "pairwise_delta05": result["pairwise_accuracy_delta05"],
        "Spearman_ge5": result["candidate_ge5_Spearman"],
        "top1_accuracy": result["top1_accuracy"],
        "top3_mean_regret": result["top3_mean_regret"],
        "top3_median_regret": result["top3_median_regret"],
        "top3_P90_regret": result["top3_P90_regret"],
        "n": result["n"],
        "screening_n_groups": result["screening_n_groups"],
    }


def _params_from_trial(trial: optuna.Trial) -> dict[str, int | float]:
    return {
        "depth": trial.suggest_int("depth", 4, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
        "iterations": trial.suggest_int("iterations", 400, 2500),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "rsm": trial.suggest_float("rsm", 0.5, 1.0),
        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
    }


def _make_model(params: dict, *, seed: int, n_jobs: int) -> CatBoostRegressor:
    return CatBoostRegressor(
        **params,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
    )


def _write_trial_table(study: optuna.Study, path: Path) -> None:
    rows: list[dict] = []
    for trial in study.trials:
        row = {
            "number": trial.number,
            "state": trial.state.name,
            "objective_value_RMSE": trial.value,
            **{f"param_{key}": value for key, value in trial.params.items()},
            **trial.user_attrs,
        }
        rows.append(row)
    pd.DataFrame(rows).sort_values("number").to_csv(path, index=False)


def _stability(
    study: optuna.Study,
    train_input: np.ndarray,
    validation_input: np.ndarray,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    y_train: np.ndarray,
    y_validation: np.ndarray,
    *,
    n_jobs: int,
    seeds: tuple[int, ...],
    output: Path,
) -> tuple[pd.DataFrame, dict]:
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None]
    selected_trials = sorted(completed, key=lambda trial: float(trial.value))[:3]
    if len(selected_trials) < 3:
        raise RuntimeError("stability requires three completed HPO trials")
    rows: list[dict] = []
    for rank, trial in enumerate(selected_trials, start=1):
        for seed in seeds:
            model = _make_model(trial.params, seed=seed, n_jobs=n_jobs)
            model.fit(
                train_input,
                y_train,
                eval_set=(validation_input, y_validation),
                early_stopping_rounds=100,
                use_best_model=True,
            )
            pred = np.asarray(model.predict(validation_input), dtype=float)
            metrics = trial_metrics(validation_frame, y_validation, pred)
            rows.append(
                {
                    "trial_number": trial.number,
                    "trial_rank_by_RMSE": rank,
                    "seed": seed,
                    "best_iteration": int(model.get_best_iteration()),
                    **metrics,
                }
            )
            del model, pred
            gc.collect()
    table = pd.DataFrame(rows)
    table.to_csv(output / "stability.csv", index=False)
    summaries: list[dict] = []
    for trial_number, group in table.groupby("trial_number", sort=False):
        trial = next(item for item in selected_trials if item.number == trial_number)
        summaries.append(
            {
                "trial_number": int(trial_number),
                "trial_rank_by_RMSE": int(group["trial_rank_by_RMSE"].iloc[0]),
                "params": trial.params,
                "RMSE_mean": float(group["RMSE"].mean()),
                "RMSE_std": float(group["RMSE"].std(ddof=1)),
                "MAE_mean": float(group["MAE"].mean()),
                "pairwise_delta05_mean": float(group["pairwise_delta05"].mean()),
                "Spearman_ge5_mean": float(group["Spearman_ge5"].mean()),
                "top1_accuracy_mean": float(group["top1_accuracy"].mean()),
                "top3_mean_regret_mean": float(group["top3_mean_regret"].mean()),
            }
        )
    best_rmse = min(item["RMSE_mean"] for item in summaries)
    near = [item for item in summaries if item["RMSE_mean"] <= best_rmse + 0.005]
    frozen = sorted(
        near,
        key=lambda item: (
            item["top3_mean_regret_mean"],
            -item["pairwise_delta05_mean"],
            item["RMSE_mean"],
            item["RMSE_std"],
        ),
    )[0]
    write_json(output / "stability_summary.json", {"candidates": summaries, "selection": frozen})
    write_json(output / "frozen_params.json", frozen["params"])
    return table, frozen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", choices=list("ABCDEF"), default=V6_FEATURE_SET)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--max-rows-per-solute", type=int, default=24)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.trials < 40:
        raise ValueError("V6 HPO requires at least 40 requested trials")

    frame = load_model_frame()
    manifest = read_json(SPLITS_DIR / "development_cold_solute_fold0.json")
    verify_manifest(frame, manifest)
    outer_indices = fold_indices(frame, manifest, 0, verify=False)
    # Deliberately do not slice frame with outer_indices['test'].
    outer_train = frame.iloc[outer_indices["train"]].reset_index(drop=True)
    inner_train_idx, inner_validation_idx = inner_group_split(outer_train, seed=V6_SEED)
    inner_train_full = outer_train.iloc[inner_train_idx].reset_index(drop=True)
    inner_validation_full = outer_train.iloc[inner_validation_idx].reset_index(drop=True)
    inner_train = cap_rows_per_group(inner_train_full, max_rows=args.max_rows_per_solute)
    inner_validation = cap_rows_per_group(inner_validation_full, max_rows=args.max_rows_per_solute)
    train_groups = set(inner_train["solute_id"].astype(str))
    validation_groups = set(inner_validation["solute_id"].astype(str))
    if train_groups & validation_groups:
        raise AssertionError("inner train/validation overlap after row cap")

    caches = load_feature_caches(args.feature_set)
    x_train, x_validation, names, feature_filter, temperature_stats = base_feature_matrices(
        inner_train, inner_validation, feature_set=args.feature_set, caches=caches
    )
    y_train = inner_train["log10_mole_fraction"].to_numpy(dtype=float)
    y_validation = inner_validation["log10_mole_fraction"].to_numpy(dtype=float)

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = args.run_dir or ROOT / "results" / "v6" / "hpo" / run_id
    output = Path(output)
    output.mkdir(parents=True, exist_ok=args.run_dir is not None)
    if (output / "frozen_params.json").exists() and (output / "stability.csv").exists():
        print(f"V6 HPO already complete: {output}")
        return 0

    # Only the manifest IDs are used for the audit record.  No outer-test
    # feature, target, or frame slice is constructed during HPO.
    outer_test_ids = manifest["folds"][0]["test_sample_ids"]
    write_json(
        output / "inner_split.json",
        {
            "outer_manifest": str(SPLITS_DIR / "development_cold_solute_fold0.json"),
            "outer_train_sample_ids_hash": frame_ids_hash(outer_train),
            "outer_test_sample_ids_hash": sample_ids_hash(outer_test_ids),
            "inner_train_sample_ids": sorted(inner_train["sample_id"].astype(str).tolist()),
            "inner_validation_sample_ids": sorted(inner_validation["sample_id"].astype(str).tolist()),
            "inner_train_solute_ids": sorted(train_groups),
            "inner_validation_solute_ids": sorted(validation_groups),
            "inner_group_overlap": 0,
            "outer_test_used": False,
            "outer_test_rows_not_used_for_features_or_targets": True,
            "outer_test_count_for_audit_only": len(outer_test_ids),
            "row_cap_per_solute": args.max_rows_per_solute,
            "selection_is_target_free": True,
        },
    )
    write_json(output / "feature_filter.json", feature_filter.to_dict())
    write_json(output / "feature_names.json", feature_filter.kept_names)
    write_json(output / "config.json", {**vars(args), "run_dir": str(output), "seed": V6_SEED})

    storage = f"sqlite:///{(output / 'study.db').resolve()}"
    study = optuna.create_study(
        study_name="v6_catboost_hpo",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=V6_SEED),
    )
    y_validation_frame = inner_validation.reset_index(drop=True)

    def objective(trial: optuna.Trial) -> float:
        params = _params_from_trial(trial)
        model = _make_model(params, seed=V6_SEED, n_jobs=args.n_jobs)
        model.fit(
            x_train,
            y_train,
            eval_set=(x_validation, y_validation),
            early_stopping_rounds=100,
            use_best_model=True,
        )
        pred = np.asarray(model.predict(x_validation), dtype=float)
        metrics = trial_metrics(y_validation_frame, y_validation, pred)
        trial.set_user_attr("best_iteration", int(model.get_best_iteration()))
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                trial.set_user_attr(key, None if not np.isfinite(value) else float(value))
        del model, pred
        gc.collect()
        return float(metrics["RMSE"])

    def callback(study_value: optuna.Study, _: optuna.trial.FrozenTrial) -> None:
        _write_trial_table(study_value, output / "trials.csv")

    completed = sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)
    remaining = max(0, args.trials - completed)
    if remaining:
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=args.timeout,
            gc_after_trial=True,
            show_progress_bar=False,
            callbacks=[callback],
        )
    _write_trial_table(study, output / "trials.csv")
    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if len(completed_trials) < 40:
        summary = {
            "status": "INCOMPLETE",
            "n_trials_completed": len(completed_trials),
            "n_trials_total": len(study.trials),
            "requested_trials": args.trials,
            "outer_test_used": False,
            "run_dir": str(output),
        }
        write_json(output / "summary.json", summary)
        raise RuntimeError(f"V6 HPO stopped before 40 completed trials: {len(completed_trials)}")

    best = study.best_trial
    _, frozen = _stability(
        study,
        x_train,
        x_validation,
        inner_train,
        inner_validation,
        y_train,
        y_validation,
        n_jobs=args.n_jobs,
        seeds=(V6_SEED + 1, V6_SEED + 2, V6_SEED + 3),
        output=output,
    )
    summary = {
        "status": "COMPLETE",
        "feature_set": args.feature_set,
        "n_trials_completed": len(completed_trials),
        "n_trials_total": len(study.trials),
        "requested_trials": args.trials,
        "timeout_seconds": args.timeout,
        "best_validation_RMSE": float(best.value),
        "best_trial_number": int(best.number),
        "best_params": best.params,
        "best_iteration": best.user_attrs.get("best_iteration"),
        "frozen_params": frozen["params"],
        "frozen_trial_number": frozen["trial_number"],
        "n_raw_features": len(names),
        "n_kept_features": len(feature_filter.kept_names),
        "hpo_train_rows": len(inner_train),
        "hpo_validation_rows": len(inner_validation),
        "hpo_train_rows_full_before_cap": len(inner_train_full),
        "hpo_validation_rows_full_before_cap": len(inner_validation_full),
        "hpo_train_solutes": int(inner_train["solute_id"].nunique()),
        "hpo_validation_solutes": int(inner_validation["solute_id"].nunique()),
        "outer_train_rows": len(outer_train),
        "outer_test_rows": len(outer_test_ids),
        "outer_test_used": False,
        "feature_schema_hash": feature_schema_hash(feature_filter),
        "temperature_stats_from_inner_train": temperature_stats,
    }
    write_json(output / "summary.json", summary)
    write_provenance(
        output / "provenance.json",
        {
            **make_provenance(
                ROOT,
                config={**vars(args), "output": str(output)},
                dataset_hash=processed_hash(frame),
                split_manifest_hash=manifest["manifest_hash"],
                seed=V6_SEED,
                model_parameters={
                    "model": "CatBoostRegressor",
                    "objective": "RMSE",
                    "hpo": True,
                    "outer_test_used": False,
                    "inner_group_column": "solute_id",
                },
            ),
            "feature_schema_hash": feature_schema_hash(feature_filter),
            "catboost_version": package_version("catboost"),
        },
    )
    print(json.dumps(summary, indent=2))
    print(f"saved complete V6 HPO: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
