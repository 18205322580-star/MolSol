#!/usr/bin/env python3
"""Post-hoc domain and error-slice analysis using saved predictions only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices
from src.evaluation.domain import domain_similarity_table, summarize_domain_similarity
from src.evaluation.slices import error_slice_table
from src.features.molecules import MoleculeFeatureCache


def add_descriptors(frame: pd.DataFrame, cache: MoleculeFeatureCache) -> pd.DataFrame:
    out = frame.copy()
    for role, column in [("solute", "canonical_solute_smiles"), ("solvent", "canonical_solvent_smiles")]:
        values = np.vstack([cache.lookup(value)[0] for value in out[column].astype(str)])
        for index, name in enumerate(("MW", "LogP", "TPSA", "HBD", "HBA", "RotatableBonds", "HeavyAtoms", "AromaticRings", "FractionCSP3", "FormalCharge")):
            out[f"{role}_{name}"] = values[:, index]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--benchmark", default=None)
    args = parser.parse_args()
    benchmark = args.benchmark or args.run.parent.name
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    manifest = read_json(SPLITS_DIR / f"{benchmark}.json")
    cache = MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features")
    predictions = pd.read_csv(args.run / "predictions.csv")
    predictions = predictions.set_index("sample_id")
    domain_tables = {"solute": [], "solvent": []}
    slice_tables = []
    for fold_number in range(manifest["n_folds"]):
        indices = fold_indices(frame, manifest, fold_number, verify=False)
        train = frame.iloc[indices["train"]].reset_index(drop=True)
        test = frame.iloc[indices["test"]].reset_index(drop=True)
        pred = predictions.loc[test["sample_id"].astype(str)].reset_index()
        y_true = pred["true_target"].to_numpy(dtype=float)
        y_pred = pred["predicted_target"].to_numpy(dtype=float)
        for role in domain_tables:
            domain_tables[role].append(domain_similarity_table(test, train, y_true, y_pred, cache, role=role))
        train_desc = add_descriptors(train, cache)
        test_desc = add_descriptors(test, cache)
        for column in ["solute_MW", "solute_LogP", "solute_TPSA", "solvent_LogP", "solvent_TPSA", "Temperature_K", "log10_mole_fraction"]:
            if column == "log10_mole_fraction":
                continue
            table = error_slice_table(train_desc, test_desc, y_true, y_pred, column)
            table["fold"] = fold_number
            table["slice_variable"] = column
            slice_tables.append(table)
    output_dir = args.run / "analysis"
    output_dir.mkdir(exist_ok=False)
    report = {}
    for role, tables in domain_tables.items():
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(output_dir / f"domain_{role}.csv", index=False)
        summary = summarize_domain_similarity(table)
        summary.to_csv(output_dir / f"domain_{role}_summary.csv", index=False)
        report[role] = summary.to_dict(orient="records")
    slices = pd.concat(slice_tables, ignore_index=True)
    slices.to_csv(output_dir / "error_slices.csv", index=False)
    write_json(output_dir / "analysis_summary.json", report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

