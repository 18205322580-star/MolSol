#!/usr/bin/env python3
"""Evaluate validation-only blends, similarity corrections, and a chemistry kNN baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, verify_manifest
from src.evaluation.similarity import (
    apply_group_residual_correction,
    fit_group_residual_correction,
    fit_similarity_residual_calibrator,
    optimize_convex_weight,
    similarity_knn_predict,
    similarity_profile,
    top_k_regret,
)
from src.features.molecules import MoleculeFeatureCache
from src.training.v5_runner import evaluate


def _load_dev_context() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "development_cold_solute_fold0.json")
    verify_manifest(frame, manifest)
    indices = fold_indices(frame, manifest, 0, verify=False)
    return frame, manifest, frame.iloc[indices["train"]].reset_index(drop=True), frame.iloc[indices["val"]].reset_index(drop=True), frame.iloc[indices["test"]].reset_index(drop=True)


def _load_run(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    return pd.read_csv(path / "predictions.csv"), np.load(path / "validation_predictions.npy")


def _slice_metrics(frame: pd.DataFrame, true: np.ndarray, pred: np.ndarray) -> dict:
    result = evaluate(frame.reset_index(drop=True), true, pred)
    result.update(top_k_regret(frame, true, pred, k=3))
    return result


def _similarity_error_table(profile: pd.DataFrame, absolute_error: np.ndarray) -> pd.DataFrame:
    table = profile.copy()
    table["absolute_error"] = np.asarray(absolute_error, dtype=float)
    rows = []
    for role in ("solute", "solvent", "min"):
        column = f"max_train_tanimoto_{role}"
        bins = pd.cut(table[column], bins=(0.0, 0.4, 0.6, 0.8, 0.9, 1.000001), right=False, include_lowest=True)
        grouped = table.assign(similarity_bin=bins).groupby("similarity_bin", observed=False)
        for similarity_bin, values in grouped:
            rows.append(
                {
                    "role": role,
                    "similarity_bin": str(similarity_bin),
                    "n": int(len(values)),
                    "MAE": float(values["absolute_error"].mean()) if len(values) else np.nan,
                    "RMSE": float(np.sqrt(np.mean(values["absolute_error"] ** 2))) if len(values) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--second-run", type=Path, required=True)
    parser.add_argument("--skip-knn", action="store_true")
    args = parser.parse_args()

    frame, manifest, train, validation, test = _load_dev_context()
    base_test, base_val = _load_run(args.base_run)
    second_test, second_val = _load_run(args.second_run)
    base_test = base_test.sort_values("sample_id").reset_index(drop=True)
    second_test = second_test.sort_values("sample_id").reset_index(drop=True)
    if base_test["sample_id"].tolist() != second_test["sample_id"].tolist():
        raise ValueError("the two test prediction files do not cover identical sample IDs")
    test_ids = base_test["sample_id"].astype(str).tolist()
    test_lookup = frame.set_index("sample_id").loc[test_ids].reset_index()
    y_test = base_test["true_target"].to_numpy(dtype=float)
    pred_base_test = base_test["predicted_target"].to_numpy(dtype=float)
    pred_second_test = second_test["predicted_target"].to_numpy(dtype=float)
    y_val = validation["log10_mole_fraction"].to_numpy(dtype=float)
    if len(base_val) != len(validation) or len(second_val) != len(validation):
        raise ValueError("validation prediction arrays do not match the fixed development fold")
    blend = optimize_convex_weight(y_val, base_val, second_val)
    pred_blend_test = blend["weight_first"] * pred_base_test + blend["weight_second"] * pred_second_test

    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    val_profile = similarity_profile(validation, train, cache)
    test_profile = similarity_profile(test_lookup, train, cache)
    base_val_residual = y_val - np.asarray(base_val, dtype=float)
    base_test_profile = test_profile.reset_index(drop=True)
    similarity_calibrator = fit_similarity_residual_calibrator(
        val_profile["max_train_tanimoto_min"].to_numpy(dtype=float), base_val_residual
    )
    pred_similarity_test = pred_base_test + similarity_calibrator.transform(
        base_test_profile["max_train_tanimoto_min"].to_numpy(dtype=float)
    )
    solvent_correction = fit_group_residual_correction(validation, base_val_residual, group_column="solvent_id")
    pred_solvent_test = pred_base_test + apply_group_residual_correction(
        test_lookup, solvent_correction, group_column="solvent_id"
    )

    model_results = {
        "base": _slice_metrics(test_lookup, y_test, pred_base_test),
        "second": _slice_metrics(test_lookup, y_test, pred_second_test),
        "validation_selected_blend": _slice_metrics(test_lookup, y_test, pred_blend_test),
        "similarity_residual_correction": _slice_metrics(test_lookup, y_test, pred_similarity_test),
        "solvent_residual_correction": _slice_metrics(test_lookup, y_test, pred_solvent_test),
    }
    model_results["validation_selected_blend"]["selection"] = blend

    similarity_table = _similarity_error_table(test_profile, np.abs(y_test - pred_base_test))
    similarity_table.to_csv(REPORTS_DIR / "v5_similarity_error.csv", index=False)
    prediction_table = test_lookup[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]].copy()
    prediction_table["true_target"] = y_test
    prediction_table["base_prediction"] = pred_base_test
    prediction_table["second_prediction"] = pred_second_test
    prediction_table["blend_prediction"] = pred_blend_test
    prediction_table["similarity_corrected_prediction"] = pred_similarity_test
    prediction_table["solvent_corrected_prediction"] = pred_solvent_test
    prediction_table = prediction_table.join(test_profile.set_index("sample_id"), on="sample_id", rsuffix="_profile")

    result = {
        "development_manifest": manifest["manifest_hash"],
        "base_run": str(args.base_run),
        "second_run": str(args.second_run),
        "outer_test_used_for_blend_selection": False,
        "model_results": model_results,
        "similarity_calibrator": similarity_calibrator.to_dict(),
        "solvent_correction": solvent_correction,
        "similarity_error_table": str(REPORTS_DIR / "v5_similarity_error.csv"),
    }
    if not args.skip_knn:
        knn_test = similarity_knn_predict(test_lookup, train, train["log10_mole_fraction"].to_numpy(dtype=float), cache)
        result["model_results"]["similarity_knn"] = _slice_metrics(test_lookup, y_test, knn_test)
        prediction_table["similarity_knn_prediction"] = knn_test
    prediction_table.to_csv(REPORTS_DIR / "v5_advanced_predictions.csv", index=False)
    write_json(REPORTS_DIR / "v5_advanced.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
