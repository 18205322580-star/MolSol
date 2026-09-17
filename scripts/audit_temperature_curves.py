#!/usr/bin/env python3
"""Audit source-consistent temperature curves before any gradient loss."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, REPORTS_DIR, write_json
from src.data.temperature import temperature_curve_audit, temperature_curve_groups


def main() -> int:
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].copy()
    audit = temperature_curve_audit(frame)
    write_json(REPORTS_DIR / "temperature_curve_audit.json", audit)
    temperature_curve_groups(frame, min_points=3, require_same_source=True, require_same_solid_form=False).to_json(
        REPORTS_DIR / "temperature_curves_source_consistent.json", orient="records", indent=2
    )
    temperature_curve_groups(frame, min_points=3, require_same_source=True, require_same_solid_form=True).to_json(
        REPORTS_DIR / "temperature_curves_strict.json", orient="records", indent=2
    )
    print(audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

