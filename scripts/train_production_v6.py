#!/usr/bin/env python3
"""Train the final V6 production bundle after formal benchmarking."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, hash_file, write_json
from src.data.splits import processed_hash
from src.evaluation.provenance import make_provenance, write_provenance
from src.features.physchem import STAGES, load_physchem_table, make_v6_feature_matrix
from src.features.rich import TrainOnlyFeatureFilter
from src.training.v6_common import V6_FEATURE_SET, V6_SEED, collapse_rank_duplicates, load_feature_caches, load_model_frame, rank_candidate_frame, rank_group_keys, validate_rank_groups, feature_schema_hash


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def regression_model(params: dict, n_jobs: int) -> CatBoostRegressor:
    values = dict(params)
    values["iterations"] = int(values["iterations"])
    values["depth"] = int(values["depth"])
    values["border_count"] = int(values["border_count"])
    return CatBoostRegressor(
        **values,
        loss_function="RMSE",
        random_seed=V6_SEED,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
    )


def ranker_model(params: dict, n_jobs: int) -> CatBoostRanker:
    return CatBoostRanker(
        depth=int(params["depth"]),
        learning_rate=float(params["learning_rate"]),
        iterations=int(params["iterations"]),
        loss_function="YetiRankPairwise",
        random_seed=V6_SEED,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
    )


def feature_kwargs(caches: dict, stage: str, physical_table: pd.DataFrame | None, stats: dict) -> dict:
    return {
        **caches,
        "feature_set": V6_FEATURE_SET,
        "temperature_stats": stats,
        "physical_table": physical_table,
        "physical_stage": stage,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--physical-stage", choices=list(STAGES), default="P0")
    parser.add_argument("--deploy-ranker", action="store_true")
    parser.add_argument("--ranker-params", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "production_model_v6")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    output = Path(args.output_dir)
    allowed_bootstrap = {"predict.py", "predict_screen.py"}
    if output.exists() and any(path.name not in allowed_bootstrap for path in output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing production bundle: {output}")
    if args.deploy_ranker and args.ranker_params is None:
        raise ValueError("--deploy-ranker requires --ranker-params")

    params = json.loads(args.params.read_text(encoding="utf-8"))
    frame = load_model_frame()
    if len(frame) != 125433:
        raise AssertionError(f"V6 production row count changed: {len(frame)}")
    caches = load_feature_caches(V6_FEATURE_SET)
    physical_table = load_physchem_table(ROOT / "data" / "solvent_physchem_v1.csv")
    temperature = pd.to_numeric(frame["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    temperature_stats = {"mean": float(np.nanmean(temperature)), "std": float(np.nanstd(temperature))}
    raw, names = make_v6_feature_matrix(frame, **feature_kwargs(caches, args.physical_stage, physical_table, temperature_stats))
    feature_filter = TrainOnlyFeatureFilter.fit(raw, names)
    x = feature_filter.transform(raw)
    y = frame["log10_mole_fraction"].to_numpy(dtype=float)
    start = time.time()
    model = regression_model(params, args.n_jobs)
    model.fit(x, y)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output / "regressor.cbm"))
    write_json(output / "feature_filter.json", feature_filter.to_dict())
    write_json(output / "feature_names.json", feature_filter.kept_names)
    del model, raw, x
    gc.collect()

    ranker_filter = None
    ranker_params = None
    if args.deploy_ranker:
        ranker_params = json.loads(args.ranker_params.read_text(encoding="utf-8"))
        rank_frame, _ = rank_candidate_frame(collapse_rank_duplicates(frame), min_candidates=3)
        rank_frame["_rank_group"] = rank_group_keys(rank_frame).to_numpy()
        rank_frame = rank_frame.sort_values(["_rank_group", "canonical_solvent_smiles", "sample_id"], kind="stable").reset_index(drop=True)
        validate_rank_groups(rank_frame, rank_frame["_rank_group"])
        rank_raw, rank_names = make_v6_feature_matrix(rank_frame, **feature_kwargs(caches, args.physical_stage, physical_table, temperature_stats))
        ranker_filter = TrainOnlyFeatureFilter.fit(rank_raw, rank_names)
        rank_x = ranker_filter.transform(rank_raw)
        rank_y = rank_frame["log10_mole_fraction"].to_numpy(dtype=float)
        rank_pool = Pool(rank_x, rank_y, group_id=rank_frame["_rank_group"].astype(str).to_numpy())
        ranker = ranker_model(ranker_params, args.n_jobs)
        ranker.fit(rank_pool, verbose=False)
        ranker.save_model(str(output / "ranker.cbm"))
        write_json(output / "ranker_feature_filter.json", ranker_filter.to_dict())
        write_json(output / "ranker_feature_names.json", ranker_filter.kept_names)
        write_json(output / "ranker_training_groups.json", {"n_rows": len(rank_frame), "n_groups": int(rank_frame["_rank_group"].nunique()), "median_group_size": float(rank_frame.groupby("_rank_group").size().median()), "min_candidates": 3})
        del ranker, rank_raw, rank_x, rank_frame
        gc.collect()

    shutil.copy2(ROOT / "data" / "solvent_physchem_v1.csv", output / "solvent_physchem_v1.csv")
    shutil.copy2(ROOT / "data" / "solvent_physchem_v1_provenance.csv", output / "solvent_physchem_v1_provenance.csv")
    shutil.copy2(ROOT / "reports" / "solvent_coverage.csv", output / "solvent_coverage.csv")
    coverage = pd.read_csv(ROOT / "reports" / "solvent_coverage.csv")
    selected = coverage.loc[coverage["meets_default_coverage"].astype(str).str.lower().eq("true"), "SMILES"].astype(str).tolist()
    schema = {
        "input_schema": ["solute_smiles", "solvent_smiles", "temperature_C or temperature_K", "solvent_density_g_ml (optional)"],
        "target": "log_mole_fraction",
        "target_column": "log10_mole_fraction",
        "feature_set": V6_FEATURE_SET,
        "physical_stage": args.physical_stage,
        "physical_properties": list(STAGES[args.physical_stage]),
        "raw_feature_count": len(names),
        "kept_feature_count": len(feature_filter.kept_names),
        "feature_names": feature_filter.kept_names,
        "ranker_feature_names": ranker_filter.kept_names if ranker_filter is not None else [],
        "ranker_score_is_not_logS": True,
    }
    write_json(output / "schema.json", schema)
    config = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_rows": len(frame),
        "dataset_hash": processed_hash(frame),
        "feature_cache_root": str(PROCESSED_DIR),
        "coverage_report": str(output / "solvent_coverage.csv"),
        "selected_solvent_count": len(selected),
        "selected_solvents": selected,
        "feature_set": V6_FEATURE_SET,
        "physical_stage": args.physical_stage,
        "physical_properties": list(STAGES[args.physical_stage]),
        "model": "CatBoostRegressor",
        "raw_feature_count": len(names),
        "kept_feature_count": len(feature_filter.kept_names),
        "model_params": params,
        "target": "log_mole_fraction",
        "temperature_stats": temperature_stats,
        "deploy_ranker": bool(args.deploy_ranker),
        "ranker_model": "CatBoostRanker" if args.deploy_ranker else None,
        "ranker_params": ranker_params,
        "training_seconds": time.time() - start,
    }
    write_json(output / "config.json", config)
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config=config,
            dataset_hash=processed_hash(frame),
            split_manifest_hash="formal cold_solute 5-fold; final full-data fit",
            seed=V6_SEED,
            model_parameters={"regression": params, "ranker": ranker_params, "catboost_version": package_version("catboost"), "physical_stage": args.physical_stage},
        ),
    )
    readme = f"""# MolSol V6 production bundle

This bundle predicts `log10(mole fraction)` for a solute/solvent/temperature row.
The regression output is `predicted_log_mole_fraction`.  The optional
`ranking_score` is produced by CatBoostRanker and is never a logS value;
when no Ranker is deployed, screening ranks explicitly fall back to the
regression prediction.

- dataset rows: {len(frame)}
- feature set: {V6_FEATURE_SET}
- physical stage: {args.physical_stage}
- deployed Ranker: {bool(args.deploy_ranker)}
- selected production solvents: {len(selected)}

Use `predict.py` and `predict_screen.py` in this directory or the corresponding
repository scripts with `--model-dir models/production_model_v6`.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    hashes = {name: hash_file(output / name) for name in ("config.json", "schema.json", "feature_filter.json", "regressor.cbm", "solvent_physchem_v1.csv", "solvent_physchem_v1_provenance.csv")}
    if (output / "ranker.cbm").is_file():
        hashes["ranker.cbm"] = hash_file(output / "ranker.cbm")
        hashes["ranker_feature_filter.json"] = hash_file(output / "ranker_feature_filter.json")
    write_json(output / "hashes.json", hashes)
    print(json.dumps({"output": str(output), "dataset_rows": len(frame), "kept_features": len(feature_filter.kept_names), "deploy_ranker": args.deploy_ranker}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
