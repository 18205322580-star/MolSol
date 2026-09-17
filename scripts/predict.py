#!/usr/bin/env python3
"""Production prediction CLI for one or more solute/solvent/temperature rows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.production import load_production_artifacts, predict_frame


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/production_model")
    parser.add_argument("--solute-smiles")
    parser.add_argument("--solvent-smiles")
    parser.add_argument("--temperature-C", dest="temperature_c", type=float)
    parser.add_argument("--temperature-K", dest="temperature_k", type=float)
    parser.add_argument("--solvent-density-g-ml", type=float)
    args = parser.parse_args()
    if args.input_csv:
        input_frame = pd.read_csv(args.input_csv)
    else:
        if not args.solute_smiles or not args.solvent_smiles or (args.temperature_c is None and args.temperature_k is None):
            parser.error("provide --input-csv or solute/solvent/temperature arguments")
        record = {"solute_smiles": args.solute_smiles, "solvent_smiles": args.solvent_smiles}
        record["temperature_C" if args.temperature_c is not None else "temperature_K"] = (
            args.temperature_c if args.temperature_c is not None else args.temperature_k
        )
        input_frame = pd.DataFrame([record])
        if args.solvent_density_g_ml is not None:
            input_frame["solvent_density_g_ml"] = args.solvent_density_g_ml
    artifacts = load_production_artifacts(args.model_dir)
    predictions = predict_frame(input_frame, artifacts)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
        print(f"wrote {args.output}")
    else:
        columns = [
            "solute_smiles",
            "solvent_smiles",
            "temperature_C",
            "temperature_K",
            "predicted_log_mole_fraction",
            "predicted_logS_Lsolvent",
            "applicability_score",
            "domain_warnings",
        ]
        print(predictions[[column for column in columns if column in predictions]].to_csv(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
