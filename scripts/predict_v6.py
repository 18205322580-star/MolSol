#!/usr/bin/env python3
"""CLI for the isolated V6 production bundle."""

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
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "production_model_v6")
    parser.add_argument("--solute-smiles")
    parser.add_argument("--solvent-smiles")
    parser.add_argument("--temperature-C", dest="temperature_c", type=float)
    parser.add_argument("--temperature-K", dest="temperature_k", type=float)
    parser.add_argument("--solvent-density-g-ml", type=float)
    args = parser.parse_args()
    if args.input_csv:
        frame = pd.read_csv(args.input_csv)
    else:
        if not args.solute_smiles or not args.solvent_smiles or (args.temperature_c is None and args.temperature_k is None):
            parser.error("provide --input-csv or solute/solvent/temperature arguments")
        frame = pd.DataFrame(
            [{
                "solute_smiles": args.solute_smiles,
                "solvent_smiles": args.solvent_smiles,
                "temperature_C": args.temperature_c,
                "temperature_K": args.temperature_k,
                "solvent_density_g_ml": args.solvent_density_g_ml,
            }]
        )
        frame = frame.dropna(axis=1, how="all")
    predictions = predict_frame(frame, load_production_artifacts(args.model_dir))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
        print(f"wrote {args.output}")
    else:
        columns = [
            "solute_smiles", "solvent_smiles", "temperature_C", "temperature_K",
            "predicted_log_mole_fraction", "predicted_logS_Lsolvent", "ranking_score",
            "ranking_score_source", "rank_within_solute_temperature", "domain_warnings",
        ]
        print(predictions[[column for column in columns if column in predictions]].to_csv(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
