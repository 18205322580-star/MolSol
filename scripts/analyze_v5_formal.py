#!/usr/bin/env python3
"""Audit formal V5 errors against train similarity and held-out corrections."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, verify_manifest
from src.evaluation.similarity import (
    apply_group_residual_correction,
    fit_group_residual_correction,
    fit_similarity_residual_calibrator,
    similarity_profile,
    top_k_regret,
)
from src.features.molecules import MoleculeFeatureCache
from src.training.v5_runner import evaluate


def _bin_table(table: pd.DataFrame, error_column: str) -> pd.DataFrame:
    rows = []
    edges = (0.0, 0.4, 0.6, 0.8, 0.9, 1.000001)
    for role in ("solute", "solvent", "min"):
        column = f"max_train_tanimoto_{role}"
        table = table.copy()
        table["similarity_bin"] = pd.cut(table[column], bins=edges, right=False, include_lowest=True)
        for similarity_bin, values in table.groupby("similarity_bin", observed=False):
            errors = values[error_column].to_numpy(dtype=float)
            rows.append({"role": role, "similarity_bin": str(similarity_bin), "n": len(values), "MAE": float(np.mean(errors)) if len(errors) else np.nan, "RMSE": float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "cold_solute.json")
    verify_manifest(frame, manifest)
    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    all_base = []
    all_profiles = []
    fold_rows = []
    for fold in range(manifest["n_folds"]):
        indices = fold_indices(frame, manifest, fold, verify=False)
        train = frame.iloc[indices["train"]].reset_index(drop=True)
        validation = frame.iloc[indices["val"]].reset_index(drop=True)
        test = pd.read_csv(args.run_dir / f"fold_{fold}" / "predictions.csv")
        val_prediction = pd.read_csv(args.run_dir / f"fold_{fold}" / "validation_predictions.csv")
        y_test = test["true_target"].to_numpy(dtype=float)
        pred_test = test["predicted_target"].to_numpy(dtype=float)
        y_val = val_prediction["true_target"].to_numpy(dtype=float)
        pred_val = val_prediction["predicted_target"].to_numpy(dtype=float)
        test_frame = frame.set_index("sample_id").loc[test["sample_id"].astype(str)].reset_index()
        profile_test = similarity_profile(test_frame, train, cache)
        profile_val = similarity_profile(validation, train, cache)
        similarity_calibrator = fit_similarity_residual_calibrator(
            profile_val["max_train_tanimoto_min"].to_numpy(dtype=float), y_val - pred_val
        )
        pred_similarity = pred_test + similarity_calibrator.transform(profile_test["max_train_tanimoto_min"].to_numpy(dtype=float))
        correction = fit_group_residual_correction(validation, y_val - pred_val, group_column="solvent_id")
        pred_solvent = pred_test + apply_group_residual_correction(test_frame, correction, group_column="solvent_id")
        for name, values in (("base", pred_test), ("similarity_corrected", pred_similarity), ("solvent_corrected", pred_solvent)):
            fold_rows.append({"fold": fold, "model": name, **evaluate(test_frame, y_test, values), **top_k_regret(test_frame, y_test, values, k=3)})
        base_out = test_frame[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]].copy()
        base_out["fold"] = fold
        base_out["true_target"] = y_test
        base_out["pred_base"] = pred_test
        base_out["pred_similarity_corrected"] = pred_similarity
        base_out["pred_solvent_corrected"] = pred_solvent
        base_out["absolute_error"] = np.abs(y_test - pred_test)
        base_out["absolute_error_similarity_corrected"] = np.abs(y_test - pred_similarity)
        base_out["absolute_error_solvent_corrected"] = np.abs(y_test - pred_solvent)
        all_base.append(base_out)
        all_profiles.append(profile_test)

    predictions = pd.concat(all_base, ignore_index=True)
    profiles = pd.concat(all_profiles, ignore_index=True).drop_duplicates("sample_id")
    merged = predictions.merge(profiles, on=["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles"], how="left", validate="one_to_one")
    bin_table = _bin_table(merged, "absolute_error")
    bin_table.to_csv(REPORTS_DIR / "v5_formal_similarity_error.csv", index=False)
    result = {
        "run_dir": str(args.run_dir),
        "fold_model_metrics": fold_rows,
        "base_global_metrics": evaluate(frame.set_index("sample_id").loc[predictions["sample_id"]].reset_index(), predictions["true_target"], predictions["pred_base"]),
        "similarity_corrected_global_metrics": evaluate(frame.set_index("sample_id").loc[predictions["sample_id"]].reset_index(), predictions["true_target"], predictions["pred_similarity_corrected"]),
        "solvent_corrected_global_metrics": evaluate(frame.set_index("sample_id").loc[predictions["sample_id"]].reset_index(), predictions["true_target"], predictions["pred_solvent_corrected"]),
        "similarity_error_spearman": {
            column: float(spearmanr(merged[column], merged["absolute_error"], nan_policy="omit").statistic)
            for column in ("max_train_tanimoto_solute", "max_train_tanimoto_solvent", "max_train_tanimoto_min")
        },
        "similarity_error_table": str(REPORTS_DIR / "v5_formal_similarity_error.csv"),
        "corrections_are_validation_fitted": True,
    }
    write_json(REPORTS_DIR / "v5_formal_advanced.json", result)
    merged.to_csv(REPORTS_DIR / "v5_formal_predictions_with_domain.csv", index=False)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
