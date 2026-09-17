#!/usr/bin/env python3
"""Finalize a V5 formal run whose fold training completed before metadata writing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import processed_hash, verify_manifest
from src.evaluation.provenance import make_provenance, write_provenance
from src.evaluation.metrics import (
    pairwise_solvent_preference,
    ranking_metrics,
    regression_metrics,
    screening_metrics,
    within_solute_metrics,
)


def evaluate(frame: pd.DataFrame, true, pred) -> dict:
    result = regression_metrics(true, pred)
    result.update(within_solute_metrics(frame, true, pred))
    result.update(pairwise_solvent_preference(frame, true, pred))
    result.update(ranking_metrics(frame, true, pred))
    result.update(screening_metrics(frame, true, pred))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--params", type=Path, default=ROOT / "configs/v5_hpo_candidate.json")
    args = parser.parse_args()
    run = args.run_dir
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "cold_solute.json")
    verify_manifest(frame, manifest)
    predictions = pd.read_csv(run / "predictions.csv")
    validation = pd.read_csv(run / "validation_predictions.csv")
    by_id = frame.set_index("sample_id")
    test_frame = by_id.loc[predictions["sample_id"].astype(str)].reset_index()
    global_metrics = evaluate(test_frame, predictions["true_target"], predictions["predicted_target"])
    fold_metrics = []
    for fold_dir in sorted(run.glob("fold_*")):
        metrics_path = fold_dir / "metrics.json"
        if metrics_path.is_file():
            fold_metrics.append(json.loads(metrics_path.read_text(encoding="utf-8")))
    if len(fold_metrics) != manifest["n_folds"]:
        raise ValueError(f"expected {manifest['n_folds']} fold metrics, found {len(fold_metrics)}")
    metric_keys = [key for key, value in fold_metrics[0].items() if key != "fold" and isinstance(value, (int, float))]
    numeric = lambda key: [float(row[key]) for row in fold_metrics if pd.notna(row.get(key))]
    params = json.loads(args.params.read_text(encoding="utf-8"))
    config = {
        "benchmark": "cold_solute",
        "feature_set": "F",
        "model": "catboost",
        "include_pair_features": False,
        "n_estimators": int(params.get("iterations", 130)),
        "model_params": params,
        "finalized_without_retraining": True,
    }
    summary = {
        "benchmark": "cold_solute",
        "feature_set": "F",
        "model": "catboost",
        "include_pair_features": False,
        "n_estimators": int(params.get("iterations", 130)),
        "model_params": params,
        "folds_run": list(range(manifest["n_folds"])),
        "global_test_metrics": global_metrics,
        "fold_metrics": fold_metrics,
        "metric_mean": {key: sum(numeric(key)) / len(numeric(key)) if numeric(key) else float("nan") for key in metric_keys},
        "metric_std": {key: (pd.Series(numeric(key)).std(ddof=1) if len(numeric(key)) > 1 else float("nan")) for key in metric_keys},
        "validation_rows": len(validation),
        "finalized_without_retraining": True,
    }
    write_json(run / "metrics.json", summary)
    write_json(run / "config.json", config)
    write_provenance(
        run / "provenance.json",
        make_provenance(
            ROOT,
            config=config,
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=20260916,
            model_parameters={"model": "catboost", "feature_set": "F", "model_params": params, "train_only_filter": True},
        ),
    )
    print(json.dumps(global_metrics, indent=2))
    print(f"finalized formal V5 run: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
