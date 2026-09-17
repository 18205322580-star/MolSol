#!/usr/bin/env python3
"""Compute descriptor and Morgan caches once, before any fold training."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.molecules import FeatureConfig, build_cache_from_processed


def main() -> int:
    processed = ROOT / "data" / "processed" / "bigsoldb_v2_2_processed.csv"
    frame = pd.read_csv(processed, low_memory=False)
    eligible = frame.loc[frame["model_eligible"]]
    config = FeatureConfig(radius=2, n_bits=2048)
    cache = build_cache_from_processed(eligible, ROOT / "data" / "processed" / "molecule_features", config)
    print(f"cached molecules={len(cache.smiles)} descriptors={cache.descriptors.shape} fingerprints={cache.fingerprints.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

