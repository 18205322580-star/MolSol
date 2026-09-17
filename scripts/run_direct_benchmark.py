#!/usr/bin/env python3
"""Run a direct-model benchmark on a frozen split manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json
from src.data.splits import verify_manifest
from src.features.molecules import FeatureConfig, MoleculeFeatureCache
from src.training.runner import FEATURE_ABLATIONS, run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["cold_solute", "cold_scaffold", "cold_solvent", "double_cold", "new_source_holdout"], default="cold_solute")
    parser.add_argument("--model", choices=["mean", "ridge", "randomforest", "extratrees", "histgradientboosting", "catboost"], default="catboost")
    parser.add_argument("--feature-spec", choices=sorted(FEATURE_ABLATIONS), default="F_plus_pair_features")
    parser.add_argument("--smoke", action="store_true", help="use 50 estimators; still runs every frozen fold")
    parser.add_argument("--one-fold", action="store_true", help="run fold 0 only for the required smoke test")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / f"{args.benchmark}.json")
    verify_manifest(frame, manifest)
    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    run_benchmark(
        frame,
        manifest,
        cache,
        model_name=args.model,
        feature_spec=FEATURE_ABLATIONS[args.feature_spec],
        output_root=ROOT / "results" / "direct",
        n_jobs=args.n_jobs,
        smoke=args.smoke,
        fold_numbers=[0] if args.one_fold else None,
        config=vars(args),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
