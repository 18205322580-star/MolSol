#!/usr/bin/env python3
"""Generate and freeze the formal benchmark manifests."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json
from src.data.splits import make_manifest, save_manifest


def main() -> int:
    path = PROCESSED_DIR / "bigsoldb_v2_2_processed.csv"
    if not path.is_file():
        raise FileNotFoundError("Run scripts/build_processed.py first")
    frame = pd.read_csv(path, low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    if "solute_scaffold" not in frame:
        raise KeyError("processed data lacks solute_scaffold; rebuild processed data")
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    definitions = {
        "cold_solute": "solute_id",
        "cold_scaffold": "solute_scaffold",
        "cold_solvent": "solvent_id",
        "double_cold": None,
    }
    config_file = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config = config_file["splits"]
    config = {
        "seed": config["seed"],
        "n_folds": config["n_folds"],
        "val_fraction": config["validation_fraction"],
    }
    for name, group_column in definitions.items():
        manifest = make_manifest(frame, name, group_column=group_column, **config)
        save_manifest(manifest, SPLITS_DIR / f"{name}.json")
        print(f"{name}: manifest_hash={manifest['manifest_hash']}")
        for fold in manifest["folds"]:
            print(
                f"  fold {fold['fold']}: train={len(fold['train_sample_ids'])} "
                f"val={len(fold['val_sample_ids'])} test={len(fold['test_sample_ids'])} "
                f"excluded={len(fold['excluded_sample_ids'])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
