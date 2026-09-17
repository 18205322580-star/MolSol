#!/usr/bin/env python3
"""Screen a solute against the isolated V6 production solvent panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.production_v6 import load_production_artifacts, predict_frame


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solute-smiles", action="append", required=True)
    parser.add_argument("--temperature-C", dest="temperature_c", type=float, action="append", required=True)
    parser.add_argument("--solvents", help="comma-separated solvent names or canonical SMILES")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "v6" / "production_screen.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "production_model_v6")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    artifacts = load_production_artifacts(args.model_dir)
    coverage = artifacts.coverage.copy()
    entries = [value.strip() for value in args.solvents.split(",") if value.strip()] if args.solvents else []
    if entries:
        solvents: list[str] = []
        for entry in entries:
            matches = coverage.loc[(coverage["SMILES"].astype(str) == entry) | (coverage["solvent"].astype(str) == entry), "SMILES"]
            if matches.empty:
                raise ValueError(f"solvent is absent from coverage report: {entry}")
            solvents.extend(matches.astype(str).tolist())
        solvents = sorted(set(solvents))
    else:
        solvents = sorted(coverage.loc[coverage["meets_default_coverage"].astype(str).str.lower().eq("true"), "SMILES"].astype(str))
    rows = [
        {"solute_smiles": solute, "solvent_smiles": solvent, "temperature_C": temperature}
        for solute in args.solute_smiles for temperature in args.temperature_c for solvent in solvents
    ]
    output = predict_frame(pd.DataFrame(rows), artifacts)
    output = output.sort_values(["solute_smiles", "temperature_C", "ranking_score"], ascending=[True, True, False]).reset_index(drop=True)
    output["screen_recommendation"] = output["rank_within_solute_temperature"] <= args.top_k
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"wrote {args.output}; rows={len(output)}; solvents={len(solvents)}; ranker={artifacts.ranker is not None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
