#!/usr/bin/env python3
"""Freeze the BigSolDB 2.2 source holdout against verified v2.0 source IDs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, RAW_DIR, REPORTS_DIR, SPLITS_DIR, load_csv, write_json
from src.data.splits import make_new_source_manifest, save_manifest, verify_manifest


def main() -> int:
    old_path = RAW_DIR / "v2.0" / "BigSolDBv2.0.csv"
    if not old_path.is_file():
        raise FileNotFoundError("Run scripts/download_bigsoldb_v2_0.py first")
    processed = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    processed = processed.loc[processed["model_eligible"]].reset_index(drop=True)
    old = load_csv(old_path)
    old_source_ids = set(old["Source"].dropna().astype(str))
    manifest = make_new_source_manifest(processed, old_source_ids)
    verify_manifest(processed, manifest)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, SPLITS_DIR / "new_source_holdout.json")

    fold = manifest["folds"][0]
    by_id = processed.set_index("sample_id")
    train = by_id.loc[fold["train_sample_ids"]]
    test = by_id.loc[fold["test_sample_ids"]]
    train_solutes = set(train["solute_id"])
    train_solvents = set(train["solvent_id"])
    composition = {}
    for name, data in [("train", train), ("test", test)]:
        categories = []
        for _, row in data.iterrows():
            solute_seen = row["solute_id"] in train_solutes
            solvent_seen = row["solvent_id"] in train_solvents
            categories.append(
                "seen solute + seen solvent" if solute_seen and solvent_seen else
                "unseen solute + seen solvent" if not solute_seen and solvent_seen else
                "seen solute + unseen solvent" if solute_seen and not solvent_seen else
                "unseen solute + unseen solvent"
            )
        counts = pd.Series(categories).value_counts().to_dict()
        composition[name] = {key: int(value) for key, value in counts.items()}
    source_overlap = set(train["source_id"]) & set(test["source_id"])
    report = {
        "manifest_hash": manifest["manifest_hash"],
        "v2_0_source_count": len(old_source_ids),
        "v2_2_test_source_count": int(test["source_id"].nunique()),
        "train_test_source_overlap_count": len(source_overlap),
        "composition": composition,
        "note": "This is a source holdout, not a temporal split; publication dates were not used.",
    }
    write_json(REPORTS_DIR / "new_source_holdout_composition.json", report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

