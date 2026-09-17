#!/usr/bin/env python3
"""Train ln(gamma) and compose it with observed solid-state properties."""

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
from src.evaluation.metrics import pairwise_solvent_preference, ranking_metrics, regression_metrics, screening_metrics, within_solute_metrics
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.molecules import MoleculeFeatureCache, make_feature_matrix
from src.models.baselines import ModelConfig, build_model
from src.thermo.identities import ln_x_ideal, log10_mole_fraction_from_ln


def evaluate(frame: pd.DataFrame, y_true: np.ndarray, pred: np.ndarray) -> dict:
    result = regression_metrics(y_true, pred)
    result.update(within_solute_metrics(frame, y_true, pred))
    result.update(pairwise_solvent_preference(frame, y_true, pred))
    result.update(ranking_metrics(frame, y_true, pred))
    result.update(screening_metrics(frame, y_true, pred))
    return result


def finite_mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["catboost", "extratrees"], default="catboost")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["strict_thermo_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "strict_thermo_cold_solute.json")
    verify_manifest(frame, manifest)
    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "results" / "thermo" / args.model / "strict_thermo_cold_solute" / run_id
    output.mkdir(parents=True, exist_ok=False)
    y_gamma = frame["ln_gamma"].to_numpy(dtype=float)
    fold_metrics = []
    predictions = []
    started = time.time()
    for fold_number in range(manifest["n_folds"]):
        indices = fold_indices(frame, manifest, fold_number, verify=False)
        train_idx, val_idx, test_idx = indices["train"], indices["val"], indices["test"]
        train = frame.iloc[train_idx]
        val = frame.iloc[val_idx]
        test = frame.iloc[test_idx]
        spec = dict(
            include_solute_descriptors=True,
            include_solvent_descriptors=True,
            include_solute_fingerprint=False,
            include_solvent_fingerprint=False,
            include_temperature=True,
            include_pair_features=False,
        )
        x_train, feature_names = make_feature_matrix(train, cache, **spec)
        x_val, _ = make_feature_matrix(val, cache, **spec)
        x_test, _ = make_feature_matrix(test, cache, **spec)
        model = build_model(args.model, ModelConfig(seed=20260916 + fold_number, n_jobs=1, n_estimators=50 if args.smoke else 500))
        model.fit(x_train, y_gamma[train_idx])
        pred_gamma_test = np.asarray(model.predict(x_test), dtype=float)
        pred_gamma_val = np.asarray(model.predict(x_val), dtype=float)
        ideal = ln_x_ideal(test["Temperature_K"], test["melting_point_K"], test["fusion_enthalpy_kJ_mol"])
        pred_logx = log10_mole_fraction_from_ln(ideal - pred_gamma_test)
        metrics = evaluate(test.reset_index(drop=True), test["log10_mole_fraction"].to_numpy(dtype=float), pred_logx)
        metrics.update({"fold": fold_number, "n_train": len(train), "n_val": len(val), "n_test": len(test)})
        fold_metrics.append(metrics)
        pred = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source", "solid_form_label", "melting_point_K", "fusion_enthalpy_kJ_mol", "ln_gamma"]].copy()
        pred = pred.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
        pred["temperature"] = pred["Temperature_K"]
        pred["true_target"] = test["log10_mole_fraction"].to_numpy(dtype=float)
        pred["predicted_target"] = pred_logx
        pred["true_ln_gamma"] = test["ln_gamma"].to_numpy(dtype=float)
        pred["predicted_ln_gamma"] = pred_gamma_test
        pred["ln_x_ideal_observed"] = ideal
        pred["fold"] = fold_number
        pred["seed"] = 20260916 + fold_number
        predictions.append(pred)
        fold_dir = output / f"fold_{fold_number}"
        fold_dir.mkdir()
        write_json(fold_dir / "metrics.json", metrics)
        pred.to_csv(fold_dir / "predictions.csv", index=False)
        np.save(fold_dir / "validation_ln_gamma_predictions.npy", pred_gamma_val)
        del model, x_train, x_val, x_test, pred_gamma_test, pred_gamma_val, train, val, test
        gc.collect()
    combined = pd.concat(predictions, ignore_index=True)
    combined.to_csv(output / "predictions.csv", index=False)
    summary = {
        "model": args.model,
        "benchmark": manifest["benchmark"],
        "fold_metrics": fold_metrics,
        "metric_mean": {key: finite_mean(fold_metrics, key) for key in fold_metrics[0] if key != "fold" and isinstance(fold_metrics[0][key], (int, float))},
        "elapsed_seconds": time.time() - started,
        "target": "ln_gamma",
        "composition": "log10_mole_fraction = (ln_x_ideal(observed Tm,Hfus) - predicted ln_gamma) / ln(10)",
    }
    write_json(output / "metrics.json", summary)
    write_json(output / "feature_names.json", feature_names)
    write_provenance(output / "provenance.json", make_provenance(ROOT, config=vars(args), dataset_hash=processed_hash(frame), split_manifest_hash=manifest["manifest_hash"], seed=20260916, model_parameters={"model": args.model, "target": "ln_gamma", "oracle_Tm_Hfus": True}))
    print(json.dumps(summary["metric_mean"], indent=2))
    print(f"saved run: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
