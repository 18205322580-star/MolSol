#!/usr/bin/env python3
"""Run the V5 rich-feature model on every fold of a frozen benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash, verify_manifest
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix
from src.models.baselines import ModelConfig, build_model
from src.training.v5_runner import evaluate


def _mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def _std(rows: list[dict], key: str) -> float:
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["cold_solute"], default="cold_solute")
    parser.add_argument("--feature-set", choices=list("ABCDEF"), default="F")
    parser.add_argument("--model", choices=["catboost", "histgradientboosting", "extratrees"], default="catboost")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--catboost-params-json", type=Path, default=None)
    args = parser.parse_args()

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / f"{args.benchmark}.json")
    verify_manifest(frame, manifest)
    molecule_cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    rdkit_cache = NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features") if args.feature_set in set("BCDEF") else None
    mordred_cache = NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features") if args.feature_set in set("CDEF") else None
    maccs_cache = NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features") if args.feature_set == "F" else None
    model_params = json.loads(args.catboost_params_json.read_text(encoding="utf-8")) if args.catboost_params_json else None

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "results" / "v5_formal" / args.feature_set / args.model / run_id
    output.mkdir(parents=True, exist_ok=False)
    y = frame["log10_mole_fraction"].to_numpy(dtype=float)
    fold_metrics: list[dict] = []
    test_predictions: list[pd.DataFrame] = []
    validation_predictions: list[pd.DataFrame] = []
    started = time.time()

    for fold in range(manifest["n_folds"]):
        indices = fold_indices(frame, manifest, fold, verify=False)
        train_idx, val_idx, test_idx = indices["train"], indices["val"], indices["test"]
        train = frame.iloc[train_idx].reset_index(drop=True)
        validation = frame.iloc[val_idx].reset_index(drop=True)
        test = frame.iloc[test_idx].reset_index(drop=True)
        temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
        stats = {"mean": float(np.mean(temperature)), "std": float(np.std(temperature))}
        common = {
            "molecule_cache": molecule_cache,
            "rdkit_cache": rdkit_cache,
            "mordred_cache": mordred_cache,
            "maccs_cache": maccs_cache,
            "feature_set": args.feature_set,
            "include_pair_features": args.pair,
            "temperature_stats": stats,
            "include_extra_temperature": False,
        }
        raw_train, names = make_v5_feature_matrix(train, **common)
        feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
        x_train = feature_filter.transform(raw_train)
        del raw_train
        raw_val, _ = make_v5_feature_matrix(validation, **common)
        raw_test, _ = make_v5_feature_matrix(test, **common)
        x_val = feature_filter.transform(raw_val)
        x_test = feature_filter.transform(raw_test)
        del raw_val, raw_test
        model = build_model(
            args.model,
            ModelConfig(seed=20260916 + fold, n_jobs=args.n_jobs, n_estimators=args.n_estimators),
            model_params=model_params,
        )
        model.fit(x_train, y[train_idx])
        pred_val = np.asarray(model.predict(x_val), dtype=float)
        pred_test = np.asarray(model.predict(x_test), dtype=float)
        metrics = evaluate(test, y[test_idx], pred_test)
        metrics.update({"fold": fold, "n_train": len(train), "n_val": len(validation), "n_test": len(test), "n_raw_features": len(names), "n_kept_features": len(feature_filter.kept_names)})
        fold_metrics.append(metrics)

        test_out = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
        test_out = test_out.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        test_out["true_target"] = y[test_idx]
        test_out["predicted_target"] = pred_test
        test_out["fold"] = fold
        test_predictions.append(test_out)
        val_out = validation[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
        val_out = val_out.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        val_out["true_target"] = y[val_idx]
        val_out["predicted_target"] = pred_val
        val_out["fold"] = fold
        validation_predictions.append(val_out)

        fold_dir = output / f"fold_{fold}"
        fold_dir.mkdir()
        test_out.to_csv(fold_dir / "predictions.csv", index=False)
        val_out.to_csv(fold_dir / "validation_predictions.csv", index=False)
        write_json(fold_dir / "metrics.json", metrics)
        write_json(fold_dir / "feature_filter.json", feature_filter.to_dict())
        write_json(fold_dir / "feature_names.json", feature_filter.kept_names)
        del model, x_train, x_val, x_test, pred_val, pred_test, train, validation, test
        gc.collect()
        print(json.dumps({"fold": fold, "RMSE": metrics["RMSE"], "MAE": metrics["MAE"], "n_kept_features": metrics["n_kept_features"]}))

    combined_test = pd.concat(test_predictions, ignore_index=True)
    combined_validation = pd.concat(validation_predictions, ignore_index=True)
    combined_test.to_csv(output / "predictions.csv", index=False)
    combined_validation.to_csv(output / "validation_predictions.csv", index=False)
    global_metrics = evaluate(
        frame.set_index("sample_id").loc[combined_test["sample_id"]].reset_index(drop=True),
        combined_test["true_target"].to_numpy(dtype=float),
        combined_test["predicted_target"].to_numpy(dtype=float),
    )
    numeric_keys = [key for key, value in fold_metrics[0].items() if key != "fold" and isinstance(value, (int, float))]
    summary = {
        "benchmark": args.benchmark,
        "feature_set": args.feature_set,
        "model": args.model,
        "include_pair_features": args.pair,
        "n_estimators": args.n_estimators,
        "model_params": model_params or {},
        "folds_run": list(range(manifest["n_folds"])),
        "global_test_metrics": global_metrics,
        "fold_metrics": fold_metrics,
        "metric_mean": {key: _mean(fold_metrics, key) for key in numeric_keys},
        "metric_std": {key: _std(fold_metrics, key) for key in numeric_keys},
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "metrics.json", summary)
    config_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(output / "config.json", config_args)
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config=config_args,
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=20260916,
            model_parameters={"model": args.model, "feature_set": args.feature_set, "n_estimators": args.n_estimators, "train_only_filter": True},
        ),
    )
    print(json.dumps(summary["global_test_metrics"], indent=2))
    print(f"saved formal V5 run: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
