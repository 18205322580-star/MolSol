#!/usr/bin/env python3
"""Validate and canonicalize new laboratory measurements without touching raw data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.canonicalize import canonicalize_smiles


REQUIRED = {"solute_smiles", "solvent_smiles", "temperature_C", "measured_log_x", "date", "notes"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/lab_measurements.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/lab_measurements_canonical.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/lab_data_update.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    missing = sorted(REQUIRED - set(frame.columns))
    if missing:
        raise ValueError(f"lab template is missing columns: {missing}")
    output = frame.copy()
    output["canonical_solute_smiles"] = output["solute_smiles"].map(canonicalize_smiles)
    output["canonical_solvent_smiles"] = output["solvent_smiles"].map(canonicalize_smiles)
    output["temperature_C"] = pd.to_numeric(output["temperature_C"], errors="coerce")
    output["temperature_K"] = output["temperature_C"] + 273.15
    output["measured_log_x"] = pd.to_numeric(output["measured_log_x"], errors="coerce")
    coverage_path = ROOT / "reports/solvent_coverage.csv"
    coverage = pd.read_csv(coverage_path) if coverage_path.is_file() else pd.DataFrame(columns=["SMILES", "meets_default_coverage"])
    covered = set(coverage.loc[coverage.get("meets_default_coverage", False).astype(bool), "SMILES"].astype(str)) if len(coverage) else set()
    output["solvent_in_coverage_default"] = output["canonical_solvent_smiles"].astype(str).isin(covered)
    output["valid_smiles"] = output["canonical_solute_smiles"].notna() & output["canonical_solvent_smiles"].notna()
    output["valid_temperature"] = output["temperature_K"].between(200.0, 500.0, inclusive="both")
    output["valid_measured_log_x"] = np.isfinite(output["measured_log_x"])
    output["valid_for_update"] = output[["valid_smiles", "valid_temperature", "valid_measured_log_x"]].all(axis=1)
    output["condition_id"] = output.apply(
        lambda row: hashlib.sha256(
            "\x1f".join(
                [str(row["canonical_solute_smiles"]), str(row["canonical_solvent_smiles"]), str(row["temperature_K"]), str(row["date"])]
            ).encode("utf-8")
        ).hexdigest()[:20],
        axis=1,
    )
    output.to_csv(args.output, index=False)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "rows": len(output),
        "valid_for_update": int(output["valid_for_update"].sum()),
        "invalid_rows": int((~output["valid_for_update"]).sum()),
        "duplicate_condition_ids": int(output["condition_id"].duplicated().sum()),
        "solvents_outside_default_coverage": int((~output["solvent_in_coverage_default"]).sum()),
        "model_retraining_not_run": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
