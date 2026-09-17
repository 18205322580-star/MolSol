#!/usr/bin/env python3
"""Freeze fold 0 of cold-solute as the cheap development benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, sha256_json, write_json
from src.data.splits import processed_hash, save_manifest, verify_manifest


def main() -> int:
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    base = read_json(SPLITS_DIR / "cold_solute.json")
    verify_manifest(frame, base)
    source_fold = base["folds"][0]
    manifest = {
        "manifest_version": 1,
        "benchmark": "development_cold_solute_fold0",
        "dataset_version": "BigSolDB 2.2",
        "processed_hash": processed_hash(frame),
        "seed": base["seed"],
        "n_folds": 1,
        "grouping_key": "solute_id; inherited cold_solute fold 0",
        "source_manifest_hash": base["manifest_hash"],
        "folds": [source_fold],
    }
    manifest["manifest_hash"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_hash"})
    verify_manifest(frame, manifest)
    save_manifest(manifest, SPLITS_DIR / "development_cold_solute_fold0.json")
    write_json(
        PROCESSED_DIR / "development_benchmark_summary.json",
        {
            "benchmark": manifest["benchmark"],
            "manifest_hash": manifest["manifest_hash"],
            "source_manifest_hash": base["manifest_hash"],
            "n_train": len(source_fold["train_sample_ids"]),
            "n_val": len(source_fold["val_sample_ids"]),
            "n_test": len(source_fold["test_sample_ids"]),
        },
    )
    print(manifest["benchmark"], manifest["manifest_hash"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
