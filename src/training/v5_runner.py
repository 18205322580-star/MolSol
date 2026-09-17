"""Small CPU-friendly development runner for the known-solvent V5 track."""

from __future__ import annotations

import gc
import json
import time
import uuid
from dataclasses import asdict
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
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix
from src.models.baselines import ModelConfig, build_model


def evaluate(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = regression_metrics(y_true, y_pred)
    result.update(within_solute_metrics(frame, y_true, y_pred))
    result.update(pairwise_solvent_preference(frame, y_true, y_pred))
    result.update(ranking_metrics(frame, y_true, y_pred))
    result.update(screening_metrics(frame, y_true, y_pred))
    return result


def _make_catboost_with_identity(config: ModelConfig, model_params: dict | None = None):
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("CatBoost is not installed; install molsol[catboost]") from exc
    parameters = {
        "iterations": config.n_estimators,
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "random_seed": config.seed,
        "thread_count": config.n_jobs,
        "verbose": False,
        "allow_writing_files": False,
    }
    parameters.update(model_params or {})
    return CatBoostRegressor(**parameters)


def _as_model_frame(matrix: np.ndarray, names: list[str], frame: pd.DataFrame, identity: bool) -> pd.DataFrame:
    output = pd.DataFrame(matrix, columns=names)
    if identity:
        output["solvent_identity"] = frame["solvent_id"].astype(str).to_numpy()
    return output


def run_development(
    frame: pd.DataFrame,
    manifest: dict,
    molecule_cache: MoleculeFeatureCache,
    *,
    feature_set: str,
    rdkit_cache: NumericMoleculeCache | None = None,
    mordred_cache: NumericMoleculeCache | None = None,
    maccs_cache: NumericMoleculeCache | None = None,
    model_name: str = "catboost",
    include_pair_features: bool = False,
    include_solvent_identity: bool = False,
    n_estimators: int = 50,
    n_jobs: int = 1,
    model_params: dict | None = None,
    output_root: str | Path,
) -> Path:
    if manifest["n_folds"] != 1:
        raise ValueError("development runner requires a one-fold manifest")
    verify_manifest(frame, manifest)
    indices = fold_indices(frame, manifest, 0, verify=False)
    train = frame.iloc[indices["train"]].reset_index(drop=True)
    validation = frame.iloc[indices["val"]].reset_index(drop=True)
    test = frame.iloc[indices["test"]].reset_index(drop=True)
    y = frame["log10_mole_fraction"].to_numpy(dtype=float)
    seed = 20260916
    start = time.time()

    train_temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    temperature_stats = {"mean": float(np.mean(train_temperature)), "std": float(np.std(train_temperature))}
    raw_train, names = make_v5_feature_matrix(
        train,
        molecule_cache=molecule_cache,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        feature_set=feature_set,
        include_pair_features=include_pair_features,
        temperature_stats=temperature_stats,
        include_extra_temperature=False,
    )
    feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
    x_train = feature_filter.transform(raw_train)
    del raw_train
    raw_validation, _ = make_v5_feature_matrix(
        validation,
        molecule_cache=molecule_cache,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        feature_set=feature_set,
        include_pair_features=include_pair_features,
        temperature_stats=temperature_stats,
        include_extra_temperature=False,
    )
    raw_test, _ = make_v5_feature_matrix(
        test,
        molecule_cache=molecule_cache,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        feature_set=feature_set,
        include_pair_features=include_pair_features,
        temperature_stats=temperature_stats,
        include_extra_temperature=False,
    )
    x_validation = feature_filter.transform(raw_validation)
    x_test = feature_filter.transform(raw_test)
    del raw_validation, raw_test

    config = ModelConfig(seed=seed, n_jobs=n_jobs, n_estimators=n_estimators)
    if include_solvent_identity and model_name != "catboost":
        raise ValueError("solvent identity is supported only by native CatBoost in this runner")
    if include_solvent_identity:
        train_input = _as_model_frame(x_train, feature_filter.kept_names, train, True)
        validation_input = _as_model_frame(x_validation, feature_filter.kept_names, validation, True)
        test_input = _as_model_frame(x_test, feature_filter.kept_names, test, True)
        model = _make_catboost_with_identity(config, model_params)
        model.fit(train_input, y[indices["train"]], cat_features=["solvent_identity"])
    else:
        train_input, validation_input, test_input = x_train, x_validation, x_test
        model = build_model(model_name, config, model_params=model_params)
        model.fit(train_input, y[indices["train"]])
    pred_validation = np.asarray(model.predict(validation_input), dtype=float)
    pred_test = np.asarray(model.predict(test_input), dtype=float)
    fold_metrics = evaluate(test, y[indices["test"]], pred_test)
    fold_metrics.update({"fold": 0, "n_train": len(train), "n_val": len(validation), "n_test": len(test)})

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = Path(output_root) / f"{feature_set}_{'pair' if include_pair_features else 'base'}" / (
        f"{model_name}{'_solvent_id' if include_solvent_identity else ''}"
    ) / run_id
    output.mkdir(parents=True, exist_ok=False)
    prediction = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "Source"]].copy()
    prediction = prediction.rename(columns={"canonical_solute_smiles": "solute", "canonical_solvent_smiles": "solvent"})
    prediction["true_target"] = y[indices["test"]]
    prediction["predicted_target"] = pred_test
    prediction["fold"] = 0
    prediction.to_csv(output / "predictions.csv", index=False)
    np.save(output / "validation_predictions.npy", pred_validation)
    write_json(output / "metrics.json", {**fold_metrics, "elapsed_seconds": time.time() - start})
    write_json(output / "feature_filter.json", feature_filter.to_dict())
    write_json(output / "feature_names.json", feature_filter.kept_names)
    write_json(
        output / "config.json",
        {
            "model": model_name,
            "feature_set": feature_set,
            "include_pair_features": include_pair_features,
            "include_solvent_identity": include_solvent_identity,
            "n_estimators": n_estimators,
            "model_params": model_params or {},
            "seed": seed,
            "development_manifest": manifest["manifest_hash"],
        },
    )
    write_provenance(
        output / "provenance.json",
        make_provenance(
            Path(__file__).resolve().parents[2],
            config={"feature_set": feature_set, "include_pair_features": include_pair_features, "include_solvent_identity": include_solvent_identity},
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=seed,
            model_parameters={"model": model_name, "n_estimators": n_estimators, "train_only_feature_filter": True},
        ),
    )
    del model, x_train, x_validation, x_test, train_input, validation_input, test_input
    gc.collect()
    print(json.dumps(fold_metrics, indent=2))
    print(f"saved development run: {output}")
    return output
