#!/usr/bin/env python3
"""Restrict an already-frozen split to STRICT_THERMO rows without reassigning groups."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import processed_hash, save_manifest, verify_manifest


def main() -> int:
    full = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    strict = full.loc[full["strict_thermo_eligible"]].reset_index(drop=True)
    strict_ids = set(strict["sample_id"].astype(str))
    base = read_json(SPLITS_DIR / "cold_solute.json")
    folds = []
    for fold in base["folds"]:
        narrowed = {
            "fold": fold["fold"],
            "train_sample_ids": sorted(set(fold["train_sample_ids"]) & strict_ids),
            "val_sample_ids": sorted(set(fold["val_sample_ids"]) & strict_ids),
            "test_sample_ids": sorted(set(fold["test_sample_ids"]) & strict_ids),
            "excluded_sample_ids": sorted(set(fold["excluded_sample_ids"]) & strict_ids),
        }
        folds.append(narrowed)
    manifest = {
        "manifest_version": 1,
        "benchmark": "strict_thermo_cold_solute",
        "dataset_version": "BigSolDB 2.2",
        "processed_hash": processed_hash(strict),
        "seed": base["seed"],
        "n_folds": base["n_folds"],
        "grouping_key": base["grouping_key"],
        "source_manifest_hash": base["manifest_hash"],
        "folds": folds,
    }
    from src.data.io import sha256_json

    manifest["manifest_hash"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_hash"})
    verify_manifest(strict, manifest)
    save_manifest(manifest, SPLITS_DIR / "strict_thermo_cold_solute.json")
    write_json(PROCESSED_DIR / "strict_thermo_manifest_summary.json", {"n_rows": len(strict), "manifest_hash": manifest["manifest_hash"]})
    print(f"strict rows={len(strict)} manifest_hash={manifest['manifest_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

