#!/usr/bin/env python3
"""Test-time information ablations for the descriptor-only CatBoost model.

The model is fitted once per frozen fold. Perturbations use statistics from the
training fold only and are applied to test features after fitting. This keeps
the exercise an information-use diagnostic, not a second model-selection loop.
"""

from __future__ import annotations

import argparse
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
from src.evaluation.metrics import (
    pairwise_solvent_preference,
    ranking_metrics,
    regression_metrics,
    screening_metrics,
    within_solute_metrics,
)
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.molecules import MoleculeFeatureCache, make_feature_matrix
from src.models.baselines import ModelConfig, build_model


def evaluate(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = regression_metrics(y_true, y_pred)
    result.update(within_solute_metrics(frame, y_true, y_pred))
    result.update(pairwise_solvent_preference(frame, y_true, y_pred))
    result.update(ranking_metrics(frame, y_true, y_pred))
    result.update(screening_metrics(frame, y_true, y_pred))
    return result


def finite_mean(values: pd.Series) -> float:
    numeric = values.to_numpy(dtype=float)
    numeric = numeric[np.isfinite(numeric)]
    return float(np.mean(numeric)) if len(numeric) else float("nan")


def perturbations(
    x_train: np.ndarray,
    x_test: np.ndarray,
    feature_names: list[str],
    test_frame: pd.DataFrame,
    seed: int,
) -> dict[str, np.ndarray]:
    """Return train-only mean/median and within-screening permutation variants."""

    out = {"baseline": x_test.copy()}
    names = np.asarray(feature_names)
    solute_mask = np.char.startswith(names.astype(str), "solute_")
    solvent_mask = np.char.startswith(names.astype(str), "solvent_")
    temp_mask = np.isin(names, ["Temperature_K", "inverse_T_K"])
    if not solute_mask.any() or not solvent_mask.any() or not temp_mask.any():
        raise ValueError("descriptor-only CatBoost ablation requires solute, solvent, and temperature features")

    solute_mean = np.mean(x_train[:, solute_mask], axis=0)
    solvent_mean = np.mean(x_train[:, solvent_mask], axis=0)
    out["solute_features_to_train_mean"] = x_test.copy()
    out["solute_features_to_train_mean"][:, solute_mask] = solute_mean
    out["solvent_features_to_train_mean"] = x_test.copy()
    out["solvent_features_to_train_mean"][:, solvent_mask] = solvent_mean

    temperature_median = float(np.median(x_train[:, names == "Temperature_K"]))
    out["temperature_to_train_median"] = x_test.copy()
    out["temperature_to_train_median"][:, names == "Temperature_K"] = temperature_median
    out["temperature_to_train_median"][:, names == "inverse_T_K"] = 1.0 / temperature_median

    permuted = x_test.copy()
    rng = np.random.default_rng(seed)
    group_keys = ["canonical_solute_smiles", "Temperature_K"]
    for index in test_frame.reset_index(drop=True).groupby(group_keys, sort=False).groups.values():
        positions = np.asarray(list(index), dtype=np.int64)
        if len(positions) > 1:
            source_positions = rng.permutation(positions)
            permuted[np.ix_(positions, solvent_mask)] = permuted[np.ix_(source_positions, solvent_mask)]
    out["solvent_features_within_screening_permutation"] = permuted
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["cold_solute", "cold_scaffold", "cold_solvent", "double_cold", "new_source_holdout"], default="cold_solute")
    parser.add_argument("--smoke", action="store_true", help="use 50 CatBoost iterations")
    parser.add_argument("--one-fold", action="store_true", help="run fold 0 only")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / f"{args.benchmark}.json")
    verify_manifest(frame, manifest)
    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "results" / "feature_ablation" / "catboost" / manifest["benchmark"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    y = frame["log10_mole_fraction"].to_numpy(dtype=float)
    fold_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []
    fold_numbers = [0] if args.one_fold else list(range(manifest["n_folds"]))
    for fold_number in fold_numbers:
        indices = fold_indices(frame, manifest, fold_number, verify=False)
        train = frame.iloc[indices["train"]].reset_index(drop=True)
        test = frame.iloc[indices["test"]].reset_index(drop=True)
        spec = {
            "include_solute_descriptors": True,
            "include_solvent_descriptors": True,
            "include_solute_fingerprint": False,
            "include_solvent_fingerprint": False,
            "include_temperature": True,
            "include_pair_features": False,
        }
        x_train, names = make_feature_matrix(train, cache, **spec)
        x_test, _ = make_feature_matrix(test, cache, **spec)
        model = build_model("catboost", ModelConfig(seed=20260916 + fold_number, n_jobs=args.n_jobs, n_estimators=50 if args.smoke else 500))
        model.fit(x_train, y[indices["train"]])
        variant_x = perturbations(x_train, x_test, names, test, 20260916 + fold_number)
        variant_pred = {name: np.asarray(model.predict(values), dtype=float) for name, values in variant_x.items()}
        for name, pred in variant_pred.items():
            metrics = evaluate(test, y[indices["test"]], pred)
            metrics.update({"fold": fold_number, "variant": name, "n_train": len(train), "n_test": len(test)})
            fold_rows.append(metrics)
        pred = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
        pred = pred.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        pred["true_target"] = y[indices["test"]]
        pred["fold"] = fold_number
        for name, values in variant_pred.items():
            pred[f"predicted_{name}"] = values
        prediction_rows.append(pred)
        write_json(output / f"fold_{fold_number}_metrics.json", {"fold": fold_number, "metrics": [row for row in fold_rows if row["fold"] == fold_number]})

    metrics_frame = pd.DataFrame(fold_rows)
    metrics_frame.to_csv(output / "metrics_by_fold.csv", index=False)
    summary = {
        "benchmark": manifest["benchmark"],
        "model": "catboost",
        "feature_spec": "C_both_desc_temp",
        "n_estimators": 50 if args.smoke else 500,
        "metric_mean_by_variant": {
            variant: {
                key: finite_mean(group[key])
                for key in group.columns
                if key not in {"fold", "variant"} and pd.api.types.is_numeric_dtype(group[key])
            }
            for variant, group in metrics_frame.groupby("variant", sort=False)
        },
        "interpretation": "All perturbation statistics are training-fold statistics; permutation is within held-out solute-temperature screening groups.",
    }
    write_json(output / "metrics.json", summary)
    pd.concat(prediction_rows, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    write_json(output / "feature_names.json", names)
    write_json(output / "config.json", vars(args))
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config=vars(args),
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=20260916,
            model_parameters={"model": "catboost", "feature_spec": "C_both_desc_temp", "test_time_ablation": True},
        ),
    )
    print(json.dumps(summary["metric_mean_by_variant"], indent=2))
    print(f"saved ablation: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
