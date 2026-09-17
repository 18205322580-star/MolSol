#!/usr/bin/env python3
"""Build the cached V5 RDKit-full, Mordred-2D, and MACCS feature tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR
from src.features.rich import (
    build_maccs_cache,
    build_mordred_cache,
    build_rdkit_full_cache,
)
from src.features.molecules import MoleculeFeatureCache


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-mordred", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]]
    smiles = pd.concat(
        [frame["canonical_solute_smiles"], frame["canonical_solvent_smiles"]], ignore_index=True
    ).dropna().astype(str).tolist()
    existing = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    print(f"molecules={len(set(smiles))}; base_cache={len(existing.smiles)}")

    rdkit_cache = build_rdkit_full_cache(smiles, PROCESSED_DIR / "rdkit_full_features")
    print(f"rdkit_full shape={rdkit_cache.values.shape} nan_fraction={float(pd.isna(rdkit_cache.values).mean()):.4f}")
    maccs_cache = build_maccs_cache(smiles, PROCESSED_DIR / "maccs_features")
    print(f"maccs shape={maccs_cache.values.shape} nan_fraction={float(pd.isna(maccs_cache.values).mean()):.4f}")
    if not args.skip_mordred:
        mordred_cache = build_mordred_cache(smiles, PROCESSED_DIR / "mordred_features")
        print(f"mordred shape={mordred_cache.values.shape} nan_fraction={float(pd.isna(mordred_cache.values).mean()):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
