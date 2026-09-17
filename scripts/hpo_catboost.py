#!/usr/bin/env python3
"""Inner-validation-only CatBoost HPO for the V5 development fold."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash, verify_manifest
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", choices=list("ABCDEF"), default="F")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--solvent-identity", action="store_true")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-train-solutes", type=int, default=300)
    parser.add_argument("--max-validation-solutes", type=int, default=100)
    parser.add_argument("--min-iterations", type=int, default=300)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--min-depth", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    if args.solvent_identity and not args.feature_set:
        raise ValueError("invalid feature set")

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "development_cold_solute_fold0.json")
    verify_manifest(frame, manifest)
    indices = fold_indices(frame, manifest, 0, verify=False)
    train = frame.iloc[indices["train"]].reset_index(drop=True)
    validation = frame.iloc[indices["val"]].reset_index(drop=True)
    rng = np.random.default_rng(20260916)
    if args.max_train_solutes > 0:
        train_solutes = np.asarray(sorted(train["canonical_solute_smiles"].astype(str).unique()), dtype=object)
        if len(train_solutes) > args.max_train_solutes:
            chosen = rng.choice(train_solutes, size=args.max_train_solutes, replace=False)
            train = train.loc[train["canonical_solute_smiles"].astype(str).isin(set(chosen))].reset_index(drop=True)
    if args.max_validation_solutes > 0:
        validation_solutes = np.asarray(sorted(validation["canonical_solute_smiles"].astype(str).unique()), dtype=object)
        if len(validation_solutes) > args.max_validation_solutes:
            chosen = rng.choice(validation_solutes, size=args.max_validation_solutes, replace=False)
            validation = validation.loc[validation["canonical_solute_smiles"].astype(str).isin(set(chosen))].reset_index(drop=True)
    molecule_cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    rdkit_cache = NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features") if args.feature_set in set("BCDEF") else None
    mordred_cache = NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features") if args.feature_set in set("CDEF") else None
    maccs_cache = NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features") if args.feature_set == "F" else None
    temp = train["Temperature_K"].to_numpy(dtype=float)
    temp_stats = {"mean": float(np.mean(temp)), "std": float(np.std(temp))}
    common = {
        "molecule_cache": molecule_cache,
        "rdkit_cache": rdkit_cache,
        "mordred_cache": mordred_cache,
        "maccs_cache": maccs_cache,
        "feature_set": args.feature_set,
        "include_pair_features": args.pair,
        "temperature_stats": temp_stats,
        "include_extra_temperature": False,
    }
    raw_train, names = make_v5_feature_matrix(train, **common)
    feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
    x_train = feature_filter.transform(raw_train)
    del raw_train
    raw_validation, _ = make_v5_feature_matrix(validation, **common)
    x_validation = feature_filter.transform(raw_validation)
    del raw_validation
    if args.solvent_identity:
        train_input = pd.DataFrame(x_train, columns=feature_filter.kept_names)
        validation_input = pd.DataFrame(x_validation, columns=feature_filter.kept_names)
        train_input["solvent_identity"] = train["solvent_id"].astype(str).to_numpy()
        validation_input["solvent_identity"] = validation["solvent_id"].astype(str).to_numpy()
        cat_features = ["solvent_identity"]
    else:
        train_input, validation_input, cat_features = x_train, x_validation, []
    y_train = train["log10_mole_fraction"].to_numpy(dtype=float)
    y_validation = validation["log10_mole_fraction"].to_numpy(dtype=float)

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "results" / "v5_hpo" / args.feature_set / run_id
    output.mkdir(parents=True, exist_ok=False)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=20260916))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", args.min_depth, args.max_depth),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 100.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
            "iterations": trial.suggest_int("iterations", args.min_iterations, args.max_iterations),
        }
        model = CatBoostRegressor(
            **params,
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=20260916,
            thread_count=args.n_jobs,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(
            train_input,
            y_train,
            eval_set=(validation_input, y_validation),
            cat_features=cat_features,
            early_stopping_rounds=100,
            use_best_model=True,
        )
        pred = np.asarray(model.predict(validation_input), dtype=float)
        score = float(np.sqrt(mean_squared_error(y_validation, pred)))
        trial.set_user_attr("best_iteration", int(model.get_best_iteration()))
        del model, pred
        gc.collect()
        return score

    try:
        study.optimize(
            objective,
            n_trials=args.trials,
            timeout=args.timeout,
            gc_after_trial=True,
            show_progress_bar=False,
        )
    except KeyboardInterrupt:
        completed = [trial for trial in study.trials if trial.value is not None]
        if not completed:
            raise
    trials = study.trials_dataframe().replace({np.nan: None})
    trials.to_csv(output / "trials.csv", index=False)
    best = study.best_trial
    summary = {
        "feature_set": args.feature_set,
        "include_pair_features": args.pair,
        "include_solvent_identity": args.solvent_identity,
        "n_trials_completed": sum(trial.value is not None for trial in study.trials),
        "n_trials_total": len(study.trials),
        "requested_trials": args.trials,
        "timeout_seconds": args.timeout,
        "best_validation_RMSE": float(best.value),
        "best_params": best.params,
        "best_iteration": best.user_attrs.get("best_iteration"),
        "n_raw_features": len(names),
        "n_kept_features": len(feature_filter.kept_names),
        "hpo_train_rows": len(train),
        "hpo_validation_rows": len(validation),
        "hpo_train_solutes": int(train["canonical_solute_smiles"].nunique()),
        "hpo_validation_solutes": int(validation["canonical_solute_smiles"].nunique()),
        "outer_test_used": False,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "feature_filter.json", feature_filter.to_dict())
    write_json(output / "feature_names.json", feature_filter.kept_names)
    write_json(output / "config.json", vars(args))
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config=vars(args),
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=20260916,
            model_parameters={"model": "catboost", "hpo": True, "outer_test_used": False},
        ),
    )
    print(json.dumps(summary, indent=2))
    print(f"saved HPO study: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
