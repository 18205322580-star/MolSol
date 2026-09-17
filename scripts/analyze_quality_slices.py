#!/usr/bin/env python3
"""Slice saved predictions by protocol, solid-form, and duplicate evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR, write_json


def summarize(work: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in work.groupby(column, dropna=False, sort=True):
        error = group["true_target"] - group["predicted_target"]
        rows.append(
            {
                "slice_variable": column,
                "slice": str(value),
                "n": len(group),
                "RMSE": float(np.sqrt(np.mean(np.square(error)))),
                "MAE": float(np.mean(np.abs(error))),
                "mean_observed_duplicate_std": float(group["condition_target_std"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="completed direct run with predictions.csv")
    args = parser.parse_args()
    predictions = pd.read_csv(args.run / "predictions.csv")
    processed = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    keep = [
        "sample_id",
        "controlled_eligible",
        "protocol_equilibrium",
        "protocol_method_reported",
        "protocol_temperature_controlled",
        "solid_form_profile_available",
        "solid_form_characterized",
        "condition_id",
        "log10_mole_fraction",
    ]
    work = predictions[["sample_id", "true_target", "predicted_target"]].merge(
        processed[keep], on="sample_id", how="inner", validate="one_to_one"
    )
    if len(work) != len(predictions):
        raise ValueError("saved predictions do not map one-to-one to processed rows")
    condition_std = work.groupby("condition_id")["true_target"].transform("std").fillna(0.0)
    condition_count = work.groupby("condition_id")["sample_id"].transform("size")
    work["condition_target_std"] = condition_std
    work["duplicate_condition"] = condition_count > 1
    variables = [
        "controlled_eligible",
        "protocol_equilibrium",
        "protocol_method_reported",
        "protocol_temperature_controlled",
        "solid_form_profile_available",
        "solid_form_characterized",
        "duplicate_condition",
    ]
    tables = [summarize(work, column) for column in variables]
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(REPORTS_DIR / "quality_slices.csv", index=False)
    write_json(
        REPORTS_DIR / "quality_slices.json",
        {
            "source_run": str(args.run.resolve()),
            "n_rows": len(work),
            "slices": result.to_dict(orient="records"),
            "interpretation": "These are conditional error slices, not causal estimates of protocol or solid-state uncertainty.",
        },
    )
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
