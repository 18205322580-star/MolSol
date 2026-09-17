#!/usr/bin/env python3
"""Screen a novel solute against a configured or coverage-default solvent panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.production import load_production_artifacts, predict_frame


def _file_entries(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _resolve_solvents(entries: list[str], coverage: pd.DataFrame) -> list[str]:
    if not entries:
        return sorted(coverage.loc[coverage["meets_default_coverage"].astype(bool), "SMILES"].astype(str))
    resolved: set[str] = set()
    for entry in entries:
        matches = coverage.loc[
            (coverage["SMILES"].astype(str) == entry) | (coverage["solvent"].astype(str) == entry), "SMILES"
        ]
        if matches.empty:
            raise ValueError(f"solvent is absent from coverage report: {entry}")
        resolved.update(matches.astype(str).tolist())
    return sorted(resolved)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solute-smiles", action="append", required=True)
    parser.add_argument("--temperature-C", dest="temperature_c", type=float, action="append", required=True)
    parser.add_argument("--solvents", help="comma-separated solvent names or canonical SMILES")
    parser.add_argument("--solvents-file", type=Path, default=ROOT / "configs/lab_solvents.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/production_screen.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/production_model")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    artifacts = load_production_artifacts(args.model_dir)
    config = yaml.safe_load((ROOT / "configs/lab_mode.yaml").read_text(encoding="utf-8")) or {}
    entries = [value.strip() for value in args.solvents.split(",") if value.strip()] if args.solvents else _file_entries(args.solvents_file)
    if not entries:
        entries = [str(value) for value in config.get("solvents", [])]
    solvents = _resolve_solvents(entries, artifacts.coverage)
    rows = [
        {"solute_smiles": solute, "solvent_smiles": solvent, "temperature_C": temperature, "solvent_source": "configured" if entries else "coverage_default"}
        for solute in args.solute_smiles
        for temperature in args.temperature_c
        for solvent in solvents
    ]
    predictions = predict_frame(pd.DataFrame(rows), artifacts)
    predictions = predictions.sort_values(
        ["solute_smiles", "temperature_C", "predicted_log_mole_fraction"], ascending=[True, True, False]
    ).reset_index(drop=True)
    predictions["rank_within_solute_temperature"] = predictions.groupby(
        ["solute_smiles", "temperature_C"], sort=False
    ).cumcount() + 1
    predictions["screen_recommendation"] = predictions["rank_within_solute_temperature"] <= args.top_k
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"wrote {args.output}; rows={len(predictions)}; solvents={len(solvents)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
