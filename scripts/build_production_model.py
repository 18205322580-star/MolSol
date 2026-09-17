#!/usr/bin/env python3
"""Train the selected known-solvent model and write a self-describing bundle."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR, file_hashes, write_json
from src.data.splits import processed_hash
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix
from src.models.baselines import ModelConfig, build_model


README = """# MolSol production model

This bundle predicts `log10(mole fraction)` for a new solute, a supplied known
solvent, and a temperature. It is trained on all model-eligible BigSolDB 2.2
rows with the frozen V5 feature schema recorded in `feature_filter.json`.

## Use

```bash
.venv/bin/python models/production_model/predict.py \\
  --input-csv input.csv --output predictions.csv
.venv/bin/python models/production_model/predict_screen.py \\
  --solute-smiles 'CCOc1ccccc1' --temperature-C 25,50
```

`predicted_logS_Lsolvent` is emitted only when the input supplies
`solvent_density_g_ml`; solvent density is not guessed. Every row includes
Tanimoto applicability fields and domain warnings. The model is not a license
to extrapolate outside those warnings.

The raw/processed dataset and feature-cache hashes are in `hashes.json`; the
exact target, feature set, train-only filter, and model parameters are in
`config.json`, `schema.json`, and `provenance.json`.
"""


def _requested_solvents(config: dict, coverage: pd.DataFrame) -> tuple[list[str], str]:
    requested = [str(value) for value in config.get("solvents", [])]
    if requested:
        resolved: set[str] = set()
        missing: list[str] = []
        for value in requested:
            matches = coverage.loc[
                (coverage["SMILES"].astype(str) == value) | (coverage["solvent"].astype(str) == value), "SMILES"
            ]
            if matches.empty:
                missing.append(value)
            else:
                resolved.update(matches.astype(str).tolist())
        if missing:
            raise ValueError(f"lab solvents not found in coverage report: {missing}")
        return sorted(resolved), "lab_config"
    return sorted(coverage.loc[coverage["meets_default_coverage"].astype(bool), "SMILES"].astype(str)), "coverage_default"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lab_mode.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "models/production_model")
    parser.add_argument("--n-estimators", type=int, default=130)
    parser.add_argument("--model-params-json", type=Path, default=ROOT / "configs/v5_hpo_candidate.json")
    parser.add_argument("--force", action="store_true", help="replace only this exact production bundle")
    args = parser.parse_args()
    output = args.output
    if output.exists() and not args.force:
        raise FileExistsError(f"production bundle exists: {output}; pass --force to replace it")
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    model_params = json.loads(args.model_params_json.read_text(encoding="utf-8")) if args.model_params_json else {}
    config_feature_set = str(config.get("feature_set", "F")).upper()
    if config_feature_set != "F":
        raise ValueError("production default is intentionally pinned to the validated F feature set")
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    coverage = pd.read_csv(REPORTS_DIR / "solvent_coverage.csv")
    selected_solvents, solvent_selection = _requested_solvents(config, coverage)
    molecule_cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    rdkit_cache = NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features")
    mordred_cache = NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features")
    maccs_cache = NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features")
    temperatures = pd.to_numeric(frame["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    temperature_stats = {"mean": float(np.mean(temperatures)), "std": float(np.std(temperatures))}
    raw, names = make_v5_feature_matrix(
        frame,
        molecule_cache=molecule_cache,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        feature_set="F",
        include_pair_features=False,
        temperature_stats=temperature_stats,
        include_extra_temperature=False,
    )
    feature_filter = TrainOnlyFeatureFilter.fit(raw, names)
    x = feature_filter.transform(raw)
    model = build_model(
        "catboost",
        ModelConfig(seed=20260916, n_jobs=1, n_estimators=args.n_estimators),
        model_params=model_params,
    )
    started = time.time()
    model.fit(x, frame["log10_mole_fraction"].to_numpy(dtype=float))
    joblib.dump(model, output / "model.joblib", compress=3)
    feature_filter_path = output / "feature_filter.json"
    write_json(feature_filter_path, feature_filter.to_dict())
    schema = {
        "target": config.get("target", "log_mole_fraction"),
        "target_column": "log10_mole_fraction",
        "secondary_target": "logS_Lsolvent",
        "feature_set": "F",
        "include_pair_features": False,
        "include_extra_temperature": False,
        "temperature_stats": temperature_stats,
        "raw_feature_count": len(names),
        "kept_feature_count": len(feature_filter.kept_names),
        "feature_names": feature_filter.kept_names,
        "input_schema": ["solute_smiles", "solvent_smiles", "temperature_C or temperature_K", "solvent_density_g_ml (optional)"],
        "categorical_mappings": {},
    }
    write_json(output / "schema.json", schema)
    bundle_config = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_set": "F",
        "include_pair_features": False,
        "include_extra_temperature": False,
        "temperature_stats": temperature_stats,
        "model": "catboost",
        "n_estimators": args.n_estimators,
        "model_params": model_params,
        "target": "log_mole_fraction",
        "temperature_range": config.get("temperature_range", {"min": None, "max": None}),
        "dataset_rows": len(frame),
        "dataset_hash": processed_hash(frame),
        "coverage_report": str(REPORTS_DIR / "solvent_coverage.csv"),
        "coverage_selection": solvent_selection,
        "selected_solvent_count": len(selected_solvents),
        "selected_solvents": selected_solvents,
        "feature_cache_root": str(PROCESSED_DIR),
        "training_seconds": time.time() - started,
    }
    write_json(output / "config.json", bundle_config)
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config=bundle_config,
            dataset_hash=processed_hash(frame),
            split_manifest_hash="not_applicable_full_training",
            seed=20260916,
            model_parameters={"model": "catboost", "feature_set": "F", "n_estimators": args.n_estimators, "train_only_filter": True},
        ),
    )
    hashes = {
        "dataset": file_hashes(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv"),
        "model": file_hashes(output / "model.joblib"),
        "feature_filter": file_hashes(feature_filter_path),
        "schema": file_hashes(output / "schema.json"),
        "config": file_hashes(output / "config.json"),
        "feature_caches": {
            name: file_hashes(PROCESSED_DIR / f"{name}.npz")
            for name in ("molecule_features", "rdkit_full_features", "mordred_features", "maccs_features")
        },
    }
    write_json(output / "hashes.json", hashes)
    (output / "README_PRODUCTION.md").write_text(README, encoding="utf-8")
    templates = output / "templates"
    templates.mkdir(exist_ok=True)
    (templates / "prediction_input.csv").write_text(
        "solute_smiles,solvent_smiles,temperature_C,solvent_density_g_ml\nCCOc1ccccc1,CCO,25,\n", encoding="utf-8"
    )
    (templates / "lab_measurements.csv").write_text(
        "solute_smiles,solvent_smiles,temperature_C,measured_log_x,date,notes\n", encoding="utf-8"
    )
    print(json.dumps({"bundle": str(output), "rows": len(frame), "kept_features": len(feature_filter.kept_names), "selected_solvents": len(selected_solvents), "training_seconds": bundle_config["training_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
