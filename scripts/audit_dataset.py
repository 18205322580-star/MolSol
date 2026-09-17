#!/usr/bin/env python3
"""Phase 1: inspect the raw BigSolDB files and write an audit ledger."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.canonicalize import CANONICALIZATION_RULE, canonicalize_main_frame
from src.data.io import RAW_DIR, RAW_FILES, REPORTS_DIR, file_hashes, load_csv, require_raw_files, write_json
from src.data.targets import validate_main_targets


def table_summary(frame: pd.DataFrame, name: str) -> dict:
    return {
        "name": name,
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_rate": {str(column): float(value) for column, value in frame.isna().mean().items()},
        "unique_counts": {str(column): int(frame[column].nunique(dropna=True)) for column in frame.columns},
    }


def solvent_mw(smiles: str | None) -> float | None:
    if not smiles or pd.isna(smiles):
        return None
    molecule = Chem.MolFromSmiles(str(smiles))
    return float(Descriptors.MolWt(molecule)) if molecule is not None else None


def main() -> int:
    require_raw_files()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict] = {}
    for filename in RAW_FILES:
        path = RAW_DIR / filename
        frame = load_csv(path)
        tables[filename] = frame
        summaries[filename] = table_summary(frame, filename)
        print(f"\n[{filename}] shape={frame.shape}")
        print("columns:", list(frame.columns))
        print("missing_rate:", {k: round(v, 4) for k, v in summaries[filename]["missing_rate"].items()})
        print("dtypes:", summaries[filename]["dtypes"])
        print("unique_counts:", summaries[filename]["unique_counts"])

    main_frame, invalid = canonicalize_main_frame(tables["BigSolDBv2.2.csv"])
    invalid_path = REPORTS_DIR / "invalid_smiles.csv"
    invalid.to_csv(invalid_path, index=False)
    print(f"\ninvalid SMILES entries: {len(invalid)} -> {invalid_path}")

    target_summary = validate_main_targets(main_frame)
    x = pd.to_numeric(main_frame["Solubility(mole_fraction)"], errors="coerce")
    y = pd.to_numeric(main_frame["LogS(mole_fraction)"], errors="coerce")
    main_frame["sample_id"] = [
        # Import lazily to keep the data contract in one place.
        __import__("src.data.io", fromlist=["stable_sample_id"]).stable_sample_id(row, index=int(index))
        for index, row in main_frame.iterrows()
    ]
    pair_key = ["canonical_solute_smiles", "canonical_solvent_smiles"]
    condition = main_frame.groupby(pair_key + ["Temperature_K"], dropna=False, sort=False)
    condition_sizes = condition.size()
    duplicate_groups = condition_sizes[condition_sizes >= 2]
    duplicate_rows = int(duplicate_groups.sum())
    duplicate_frame = main_frame.loc[main_frame.duplicated(pair_key + ["Temperature_K"], keep=False)].copy()
    duplicate_summary = {
        "duplicate_condition_count": int(len(duplicate_groups)),
        "duplicate_record_count": duplicate_rows,
        "condition_size_counts": {str(k): int((condition_sizes == k).sum()) for k in sorted(condition_sizes.unique())},
        "same_source_duplicate_rows": 0,
        "cross_source_duplicate_rows": 0,
        "within_condition_std_summary": {},
    }
    if not duplicate_frame.empty:
        source_counts = duplicate_frame.groupby(pair_key + ["Temperature_K"], dropna=False)["Source"].nunique()
        duplicate_summary["same_source_duplicate_rows"] = int(
            duplicate_frame.merge(source_counts.rename("n_sources"), on=pair_key + ["Temperature_K"])["n_sources"].eq(1).sum()
        )
        duplicate_summary["cross_source_duplicate_rows"] = int(
            duplicate_frame.merge(source_counts.rename("n_sources"), on=pair_key + ["Temperature_K"])["n_sources"].gt(1).sum()
        )
        grouped_y = duplicate_frame.groupby(pair_key + ["Temperature_K"], dropna=False)["LogS(mole_fraction)"]
        stds = grouped_y.std(ddof=1).dropna()
        duplicate_summary["within_condition_std_summary"] = {
            "n_conditions_with_std": int(stds.size),
            "mean": float(stds.mean()) if not stds.empty else None,
            "median": float(stds.median()) if not stds.empty else None,
            "max": float(stds.max()) if not stds.empty else None,
        }
        duplicate_frame.to_csv(REPORTS_DIR / "duplicate_conditions.csv", index=False)

    extremes = main_frame.loc[y.notna()].copy()
    extremes = pd.concat([extremes.nsmallest(100, "LogS(mole_fraction)"), extremes.nlargest(100, "LogS(mole_fraction)")]).drop_duplicates("sample_id")
    extremes[
        ["sample_id", "SMILES_Solute", "Solvent", "Temperature_K", "LogS(mole_fraction)", "Source"]
    ].rename(columns={"LogS(mole_fraction)": "target"}).to_csv(REPORTS_DIR / "target_extremes.csv", index=False)

    per_solute = main_frame.groupby("canonical_solute_smiles", dropna=False).size()
    per_solvent = main_frame.groupby("canonical_solvent_smiles", dropna=False).size()
    pair_counts = main_frame.groupby(pair_key, dropna=False).size()
    pair_temp_counts = main_frame.groupby(pair_key, dropna=False)["Temperature_K"].nunique()
    audit = {
        "canonicalization_rule": CANONICALIZATION_RULE,
        "raw_file_hashes": {name: file_hashes(RAW_DIR / name) for name in RAW_FILES},
        "tables": summaries,
        "main_statistics": {
            "n_rows": int(len(main_frame)),
            "n_unique_solutes": int(main_frame["canonical_solute_smiles"].nunique(dropna=True)),
            "n_unique_solvents": int(main_frame["canonical_solvent_smiles"].nunique(dropna=True)),
            "n_unique_solute_solvent_pairs": int(pair_counts.size),
            "n_unique_sources": int(main_frame["Source"].nunique(dropna=True)),
            "temperature_range_K": [float(main_frame["Temperature_K"].min()), float(main_frame["Temperature_K"].max())],
            "target_range_log10_mole_fraction": [float(y.min()), float(y.max())],
            "solute_count_distribution": {str(int(k)): int(v) for k, v in per_solute.value_counts().sort_index().items()},
            "solvent_count_distribution": {str(int(k)): int(v) for k, v in per_solvent.value_counts().sort_index().items()},
            "pair_temperature_count_distribution": {str(int(k)): int(v) for k, v in pair_temp_counts.value_counts().sort_index().items()},
            "pairs_with_at_least_n_temperatures": {
                str(n): int((pair_temp_counts >= n).sum()) for n in (2, 3, 4, 5, 8, 10)
            },
            "pairs_with_n_rows": {str(n): int((pair_counts == n).sum()) for n in (1, 2, 3, 4, 5, 8, 10)},
        },
        "target_validation": target_summary,
        "duplicate_conditions": duplicate_summary,
    }
    write_json(REPORTS_DIR / "raw_audit.json", audit)
    print(f"\nWrote {REPORTS_DIR / 'raw_audit.json'}")
    print(json.dumps({"main_statistics": audit["main_statistics"], "target_validation": target_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
