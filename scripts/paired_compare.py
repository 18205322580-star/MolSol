#!/usr/bin/env python3
"""Compare two completed runs on exactly identical prediction rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import write_json
from src.evaluation.statistics import paired_bootstrap_difference


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--unit-column", default="solute", choices=["solute", "solvent", "Source", "screening_group"])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    a = pd.read_csv(args.run_a / "predictions.csv")
    b = pd.read_csv(args.run_b / "predictions.csv")
    if set(a["sample_id"]) != set(b["sample_id"]):
        raise ValueError("prediction rows differ; paired comparison is forbidden")
    merged = a.merge(b, on="sample_id", suffixes=("_a", "_b"), validate="one_to_one")
    if not np.allclose(merged["true_target_a"], merged["true_target_b"], equal_nan=False):
        raise ValueError("true labels differ between runs")
    if args.unit_column == "screening_group":
        merged["screening_group"] = merged["solute_a"].astype(str) + "|" + merged["Temperature_K_a"].astype(str)
    else:
        source = {
            "solute": "solute_a",
            "solvent": "solvent_a",
            "Source": "Source_a",
        }[args.unit_column]
        merged[args.unit_column] = merged[source]
    result = {
        "run_a": str(args.run_a),
        "run_b": str(args.run_b),
        "n_rows": int(len(merged)),
        "unit_column": args.unit_column,
        "comparisons": [
            paired_bootstrap_difference(
                merged,
                merged["true_target_a"].to_numpy(),
                merged["predicted_target_a"].to_numpy(),
                merged["predicted_target_b"].to_numpy(),
                unit_column=args.unit_column,
                metric=metric,
                n_boot=args.n_boot,
            )
            for metric in ("R2", "RMSE", "MAE")
        ],
    }
    output = args.output or ROOT / "reports" / "paired_compare.json"
    write_json(output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

