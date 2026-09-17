"""Reproducible direct-model runner with identical split/sample contracts."""

from __future__ import annotations

import gc
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import write_json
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


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    include_solute_descriptors: bool = True
    include_solvent_descriptors: bool = True
    include_solute_fingerprint: bool = False
    include_solvent_fingerprint: bool = False
    include_temperature: bool = True
    include_pair_features: bool = False


FEATURE_ABLATIONS = {
    "A_solute_desc_temp": FeatureSpec("A_solute_desc_temp", True, False, False, False, True, False),
    "B_solvent_desc_temp": FeatureSpec("B_solvent_desc_temp", False, True, False, False, True, False),
    "C_both_desc_temp": FeatureSpec("C_both_desc_temp", True, True, False, False, True, False),
    "D_plus_solute_fp": FeatureSpec("D_plus_solute_fp", True, True, True, False, True, False),
    "E_plus_solvent_fp": FeatureSpec("E_plus_solvent_fp", True, True, True, True, True, False),
    "F_plus_pair_features": FeatureSpec("F_plus_pair_features", True, True, True, True, True, True),
}


def _features(frame: pd.DataFrame, cache: MoleculeFeatureCache, spec: FeatureSpec):
    return make_feature_matrix(
        frame,
        cache,
        include_solute_descriptors=spec.include_solute_descriptors,
        include_solvent_descriptors=spec.include_solvent_descriptors,
        include_solute_fingerprint=spec.include_solute_fingerprint,
        include_solvent_fingerprint=spec.include_solvent_fingerprint,
        include_temperature=spec.include_temperature,
        include_pair_features=spec.include_pair_features,
    )


def _safe_model_config(model_name: str, seed: int, smoke: bool, n_jobs: int) -> ModelConfig:
    return ModelConfig(seed=seed, n_jobs=n_jobs, n_estimators=50 if smoke else 500)


def _evaluate(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = regression_metrics(y_true, y_pred)
    result.update(within_solute_metrics(frame, y_true, y_pred))
    result.update(pairwise_solvent_preference(frame, y_true, y_pred))
    result.update(ranking_metrics(frame, y_true, y_pred))
    result.update(screening_metrics(frame, y_true, y_pred))
    return result


def _finite_mean(rows: list[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def _finite_std(rows: list[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def run_benchmark(
    frame: pd.DataFrame,
    manifest: dict,
    cache: MoleculeFeatureCache,
    *,
    model_name: str,
    feature_spec: FeatureSpec,
    output_root: str | Path,
    seed: int = 20260916,
    n_jobs: int = 1,
    smoke: bool = False,
    fold_numbers: list[int] | None = None,
    config: dict | None = None,
) -> Path:
    """Run all manifest folds and refuse to overwrite any existing run."""

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = Path(output_root) / model_name / manifest["benchmark"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    verify_manifest(frame, manifest)
    y = frame["log10_mole_fraction"].to_numpy(dtype=float)
    all_fold_metrics = []
    all_predictions = []
    started = time.time()
    selected_folds = list(range(manifest["n_folds"])) if fold_numbers is None else list(fold_numbers)
    if not selected_folds:
        raise ValueError("at least one fold must be selected")
    for fold_number in selected_folds:
        indices = fold_indices(frame, manifest, fold_number, verify=False)
        train_idx, val_idx, test_idx = indices["train"], indices["val"], indices["test"]
        train_frame = frame.iloc[train_idx]
        val_frame = frame.iloc[val_idx]
        test_frame = frame.iloc[test_idx]
        if len(train_frame) == 0 or len(test_frame) == 0:
            raise ValueError(f"empty train/test fold {fold_number}")
        if model_name == "mean":
            x_train = np.zeros((len(train_frame), 1), dtype=np.float32)
            x_val = np.zeros((len(val_frame), 1), dtype=np.float32)
            x_test = np.zeros((len(test_frame), 1), dtype=np.float32)
            names = ["constant_placeholder"]
        else:
            x_train, names = _features(train_frame, cache, feature_spec)
            x_val, _ = _features(val_frame, cache, feature_spec)
            x_test, _ = _features(test_frame, cache, feature_spec)
        if x_train.shape[1] != x_test.shape[1] or x_train.shape[1] != len(names):
            raise ValueError(f"feature shape mismatch in fold {fold_number}")
        model_config = _safe_model_config(model_name, seed + fold_number, smoke, n_jobs)
        model = build_model(model_name, model_config)
        # Validation is intentionally materialized for later model selection,
        # but no test row is used for fitting or early stopping.
        model.fit(x_train, y[train_idx])
        pred_test = np.asarray(model.predict(x_test), dtype=float)
        pred_val = np.asarray(model.predict(x_val), dtype=float)
        fold_metrics = _evaluate(test_frame.reset_index(drop=True), y[test_idx], pred_test)
        fold_metrics.update({"fold": fold_number, "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx)})
        all_fold_metrics.append(fold_metrics)
        prediction = test_frame[
            [
                "sample_id",
                "canonical_solute_smiles",
                "canonical_solvent_smiles",
                "Temperature_K",
                "Source",
                "solid_form_label",
                "melting_point_K",
                "fusion_enthalpy_kJ_mol",
                "ln_gamma",
            ]
        ].copy()
        prediction = prediction.rename(
            columns={
                "canonical_solute_smiles": "solute",
                "canonical_solvent_smiles": "solvent",
            }
        )
        prediction["temperature"] = prediction["Temperature_K"]
        prediction["true_target"] = y[test_idx]
        prediction["predicted_target"] = pred_test
        prediction["fold"] = fold_number
        prediction["seed"] = seed + fold_number
        all_predictions.append(prediction)
        fold_dir = output / f"fold_{fold_number}"
        fold_dir.mkdir()
        write_json(fold_dir / "metrics.json", fold_metrics)
        write_json(fold_dir / "config.json", {"model": model_name, "feature_spec": asdict(feature_spec), "seed": seed + fold_number, "smoke": smoke})
        prediction.to_csv(fold_dir / "predictions.csv", index=False)
        np.save(fold_dir / "validation_predictions.npy", pred_val)
        del model, x_train, x_val, x_test, pred_test, pred_val, train_frame, val_frame, test_frame
        gc.collect()

    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_csv(output / "predictions.csv", index=False)
    summary = {
        "benchmark": manifest["benchmark"],
        "model": model_name,
        "feature_spec": asdict(feature_spec),
        "folds_run": selected_folds,
        "fold_metrics": all_fold_metrics,
        "metric_mean": {
            key: _finite_mean(all_fold_metrics, key)
            for key in all_fold_metrics[0]
            if key not in {"fold"} and isinstance(all_fold_metrics[0][key], (int, float))
        },
        "metric_std": {
            key: _finite_std(all_fold_metrics, key)
            for key in all_fold_metrics[0]
            if key not in {"fold"} and isinstance(all_fold_metrics[0][key], (int, float))
        },
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "metrics.json", summary)
    write_json(output / "feature_names.json", names)
    write_json(output / "config.json", config or {"model": model_name, "feature_spec": asdict(feature_spec), "smoke": smoke})
    write_provenance(
        output / "provenance.json",
        make_provenance(
            Path(__file__).resolve().parents[2],
            config=config or {},
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=seed,
            model_parameters={"model": model_name, "feature_spec": asdict(feature_spec)},
        ),
    )
    print(json.dumps(summary["metric_mean"], indent=2))
    print(f"saved run: {output}")
    return output
