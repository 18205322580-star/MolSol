#!/usr/bin/env python3
"""Run one fixed cold-solute fold for fast V5 feature experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache
from src.training.v5_runner import run_development


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", choices=list("ABCDEF"), default="A")
    parser.add_argument("--model", choices=["catboost", "histgradientboosting", "extratrees"], default="catboost")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--solvent-identity", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--catboost-params-json", type=Path, default=None)
    args = parser.parse_args()
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / "development_cold_solute_fold0.json")
    molecule_cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    rdkit_cache = NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features") if args.feature_set in set("BCDEF") else None
    mordred_cache = NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features") if args.feature_set in set("CDEF") else None
    maccs_cache = NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features") if args.feature_set == "F" else None
    model_params = json.loads(args.catboost_params_json.read_text(encoding="utf-8")) if args.catboost_params_json else None
    run_development(
        frame,
        manifest,
        molecule_cache,
        feature_set=args.feature_set,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        model_name=args.model,
        include_pair_features=args.pair,
        include_solvent_identity=args.solvent_identity,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
        model_params=model_params,
        output_root=ROOT / "results" / "v5_development",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
