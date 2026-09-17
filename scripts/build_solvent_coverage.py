#!/usr/bin/env python3
"""Build the solvent coverage table used to select a known-solvent panel."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR


def main() -> int:
    config_path = ROOT / "configs/lab_mode.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    minimum = config.get("minimum_coverage", {})
    min_rows = int(minimum.get("rows", 50))
    min_solutes = int(minimum.get("unique_solutes", 20))

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].copy()
    grouped = frame.groupby("canonical_solvent_smiles", dropna=False, sort=False)
    summary = grouped.agg(
        rows=("sample_id", "size"),
        unique_solutes=("canonical_solute_smiles", "nunique"),
        temperature_min_K=("Temperature_K", "min"),
        temperature_max_K=("Temperature_K", "max"),
    ).reset_index().rename(columns={"canonical_solvent_smiles": "smiles"})
    display_names = grouped["Solvent"].agg(
        lambda values: values.dropna().astype(str).mode().iloc[0] if not values.dropna().empty else ""
    ).reset_index(name="solvent").rename(columns={"canonical_solvent_smiles": "smiles"})
    summary = summary.merge(display_names, on="smiles", how="left", validate="one_to_one")
    summary["minimum_coverage_rows"] = min_rows
    summary["minimum_coverage_unique_solutes"] = min_solutes
    summary["meets_default_coverage"] = (summary["rows"] >= min_rows) & (summary["unique_solutes"] >= min_solutes)
    requested = [str(value) for value in config.get("solvents", [])]
    summary["requested_by_lab"] = summary["smiles"].isin(requested) | summary["solvent"].isin(requested)
    summary = summary.sort_values(["meets_default_coverage", "rows", "unique_solutes"], ascending=[False, False, False])
    summary = summary.rename(columns={"smiles": "SMILES"})[
        [
            "solvent",
            "SMILES",
            "rows",
            "unique_solutes",
            "temperature_min_K",
            "temperature_max_K",
            "minimum_coverage_rows",
            "minimum_coverage_unique_solutes",
            "meets_default_coverage",
            "requested_by_lab",
        ]
    ]
    output = REPORTS_DIR / "solvent_coverage.csv"
    summary.to_csv(output, index=False)
    print(f"wrote {output}; eligible_default={int(summary['meets_default_coverage'].sum())}/{len(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
