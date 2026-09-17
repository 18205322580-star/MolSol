#!/usr/bin/env python3
"""Run the V6 CatBoost regression track on an existing manifest.

The script keeps the original regression rows (including duplicate
measurements), fits the feature filter separately inside every fold, and
never changes the V5 artifacts.  ``P0`` is the unchanged V5 F feature set;
later stages append only the audited physical-chemistry columns.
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
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash, verify_manifest
from src.evaluation.metrics import (
    pairwise_solvent_preference,
    ranking_metrics,
    regression_metrics,
    screening_metrics,
    within_solute_metrics,
)
from src.evaluation.provenance import make_provenance, write_provenance
from src.evaluation.similarity import top_k_regret
from src.features.physchem import load_physchem_table, physical_coverage, make_v6_feature_matrix
from src.training.v6_common import V6_FEATURE_SET, V6_SEED, feature_schema_hash, load_feature_caches, load_model_frame
from src.features.rich import TrainOnlyFeatureFilter


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def evaluate(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = regression_metrics(y_true, y_pred)
    result.update(within_solute_metrics(frame, y_true, y_pred))
    result.update(pairwise_solvent_preference(frame, y_true, y_pred))
    result.update(ranking_metrics(frame, y_true, y_pred))
    result.update(screening_metrics(frame, y_true, y_pred))
    result.update(top_k_regret(frame, y_true, y_pred, k=3))
    return result


def model_from_params(params: dict, *, seed: int, n_jobs: int) -> CatBoostRegressor:
    values = dict(params)
    values["iterations"] = int(values["iterations"])
    values["depth"] = int(values["depth"])
    values["border_count"] = int(values["border_count"])
    return CatBoostRegressor(
        **values,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
        od_type="Iter",
        od_wait=100,
    )


def build_split_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    stage: str,
    caches: dict,
    physical_table: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, TrainOnlyFeatureFilter, list[str], dict]:
    temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    temperature_stats = {"mean": float(np.nanmean(temperature)), "std": float(np.nanstd(temperature))}
    common = {
        **caches,
        "feature_set": V6_FEATURE_SET,
        "temperature_stats": temperature_stats,
        "physical_table": physical_table,
        "physical_stage": stage,
    }
    raw_train, names = make_v6_feature_matrix(train, **common)
    feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
    x_train = feature_filter.transform(raw_train)
    del raw_train
    raw_validation, validation_names = make_v6_feature_matrix(validation, **common)
    raw_test, test_names = make_v6_feature_matrix(test, **common)
    if validation_names != names or test_names != names:
        raise AssertionError("V6 feature names changed between train/validation/test")
    x_validation = feature_filter.transform(raw_validation)
    x_test = feature_filter.transform(raw_test)
    del raw_validation, raw_test
    return x_train, x_validation, x_test, feature_filter, names, temperature_stats


def numeric_mean_std(rows: list[dict]) -> tuple[dict, dict]:
    if not rows:
        return {}, {}
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float, np.integer, np.floating))})
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for key in keys:
        values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
        means[key] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
        stds[key] = float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else float("nan")
    return means, stds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=SPLITS_DIR / "cold_solute.json")
    parser.add_argument("--stage", choices=["P0", "P1", "P2", "P3", "P3+interaction"], default="P0")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "v6" / "formal_regression")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--run-label", default=None)
    args = parser.parse_args()

    frame = load_model_frame()
    manifest = read_json(args.manifest)
    verify_manifest(frame, manifest)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    required = {"depth", "learning_rate", "iterations", "l2_leaf_reg", "random_strength", "bagging_temperature", "rsm", "border_count"}
    if not required <= set(params):
        raise ValueError(f"frozen params missing: {sorted(required - set(params))}")
    caches = load_feature_caches(V6_FEATURE_SET)
    physical_table = None
    coverage = None
    if args.stage != "P0":
        physical_table = load_physchem_table(ROOT / "data" / "solvent_physchem_v1.csv")
        coverage = physical_coverage(physical_table)

    run_id = args.run_label or (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    output = Path(args.output_dir) / args.stage / run_id
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    all_predictions: list[pd.DataFrame] = []
    all_validation: list[pd.DataFrame] = []
    fold_metrics: list[dict] = []
    fold_filters: list[dict] = []
    y_all = frame["log10_mole_fraction"].to_numpy(dtype=float)

    for fold in range(int(manifest["n_folds"])):
        indices = fold_indices(frame, manifest, fold, verify=False)
        train = frame.iloc[indices["train"]].reset_index(drop=True)
        validation = frame.iloc[indices["val"]].reset_index(drop=True)
        test = frame.iloc[indices["test"]].reset_index(drop=True)
        x_train, x_validation, x_test, feature_filter, names, temperature_stats = build_split_features(
            train,
            validation,
            test,
            stage=args.stage,
            caches=caches,
            physical_table=physical_table,
        )
        y_train = y_all[indices["train"]]
        y_validation = y_all[indices["val"]]
        y_test = y_all[indices["test"]]
        model = model_from_params(params, seed=V6_SEED, n_jobs=args.n_jobs)
        model.fit(x_train, y_train, eval_set=(x_validation, y_validation), use_best_model=True)
        pred_validation = np.asarray(model.predict(x_validation), dtype=float)
        pred_test = np.asarray(model.predict(x_test), dtype=float)
        metrics = evaluate(test, y_test, pred_test)
        metrics.update(
            {
                "fold": fold,
                "n_train": len(train),
                "n_val": len(validation),
                "n_test": len(test),
                "n_kept_features": len(feature_filter.kept_names),
                "n_raw_features": len(names),
                "best_iteration": int(model.get_best_iteration()),
                "physical_stage": args.stage,
                "model_params": params,
            }
        )
        fold_metrics.append(metrics)
        fold_filters.append({"fold": fold, **feature_filter.to_dict(), "feature_schema_hash": feature_schema_hash(feature_filter)})

        fold_dir = output / f"fold_{fold}"
        fold_dir.mkdir()
        write_json(fold_dir / "metrics.json", metrics)
        write_json(fold_dir / "feature_filter.json", feature_filter.to_dict())
        validation_output = validation[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
        validation_output = validation_output.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        validation_output["true_target"] = y_validation
        validation_output["predicted_target"] = pred_validation
        validation_output["fold"] = fold
        validation_output.to_csv(fold_dir / "validation_predictions.csv", index=False)
        prediction = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
        prediction = prediction.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        prediction["true_target"] = y_test
        prediction["predicted_target"] = pred_test
        prediction["fold"] = fold
        prediction.to_csv(fold_dir / "predictions.csv", index=False)
        all_predictions.append(prediction)
        all_validation.append(validation_output)
        del model, x_train, x_validation, x_test, pred_validation, pred_test
        gc.collect()
        print(json.dumps({"fold": fold, "RMSE": metrics["RMSE"], "MAE": metrics["MAE"], "best_iteration": metrics["best_iteration"]}, indent=2))

    predictions = pd.concat(all_predictions, ignore_index=True)
    validation_predictions = pd.concat(all_validation, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    validation_predictions.to_csv(output / "validation_predictions.csv", index=False)
    test_frame = frame.set_index("sample_id").loc[predictions["sample_id"].astype(str)].reset_index()
    global_metrics = evaluate(test_frame, predictions["true_target"].to_numpy(), predictions["predicted_target"].to_numpy())
    metric_mean, metric_std = numeric_mean_std(fold_metrics)
    summary = {
        "status": "COMPLETE",
        "benchmark": manifest["benchmark"],
        "manifest": str(args.manifest),
        "manifest_hash": manifest["manifest_hash"],
        "feature_set": V6_FEATURE_SET,
        "physical_stage": args.stage,
        "model": "CatBoostRegressor",
        "model_params": params,
        "folds_run": list(range(int(manifest["n_folds"]))),
        "global_test_metrics": global_metrics,
        "fold_metrics": fold_metrics,
        "metric_mean": metric_mean,
        "metric_std": metric_std,
        "feature_schema_hashes": [row["feature_schema_hash"] for row in fold_filters],
        "n_rows": len(frame),
        "n_predictions": len(predictions),
        "physical_coverage": coverage,
        "elapsed_seconds": time.time() - start,
    }
    write_json(output / "metrics.json", summary)
    write_json(output / "feature_filters.json", fold_filters)
    config_args = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    write_json(output / "config.json", {**config_args, "manifest": str(args.manifest), "output": str(output), "seed": V6_SEED, "outer_test_used": True})
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config={"benchmark": manifest["benchmark"], "feature_set": V6_FEATURE_SET, "physical_stage": args.stage, "manifest": str(args.manifest)},
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=V6_SEED,
            model_parameters={"model": "CatBoostRegressor", "model_params": params, "train_only_feature_filter": True, "catboost_version": package_version("catboost")},
        ),
    )
    print(json.dumps({"output": str(output), "global_test_metrics": global_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
