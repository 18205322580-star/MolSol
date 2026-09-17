#!/usr/bin/env python3
"""Phase 2: create canonicalized, labelled, audit-preserving records."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.canonicalize import canonicalize_main_frame
from src.data.io import PROCESSED_DIR, RAW_DIR, load_csv, require_raw_files, sha256_json, write_json
from src.data.targets import validate_gamma_identity, validate_main_targets


def murcko_or_acyclic(smiles: str | None) -> str | None:
    if not smiles or pd.isna(smiles):
        return None
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    # Empty Murcko scaffolds otherwise collapse every acyclic molecule into one
    # artificial group. The fallback keeps this benchmark conservative while
    # retaining the exact Murcko result whenever one exists.
    return scaffold if scaffold else f"ACYCLIC::{smiles}"


def key_digest(*values: object, length: int = 20) -> str:
    payload = "\x1f".join("" if pd.isna(value) else str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def first_metadata_by_key(frame: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    """Collapse metadata to one row per join key without inventing missing values."""

    existing_keys = [key for key in keys if key in frame.columns]
    value_columns = [column for column in frame.columns if column not in existing_keys]
    grouped = frame.groupby(existing_keys, dropna=False, sort=False)
    values = grouped[value_columns].first().reset_index()
    counts = grouped.size().rename(f"{prefix}profile_count").reset_index()
    merged = values.merge(counts, on=existing_keys, how="left", validate="one_to_one")
    rename = {column: f"{prefix}{column}" for column in value_columns}
    return merged.rename(columns=rename)


def merge_protocol_flags(main: pd.DataFrame) -> pd.DataFrame:
    out = main.copy()
    methods_path = RAW_DIR / "BigSolDBv2.2_methods.csv"
    methods = load_csv(methods_path)
    methods["Source"] = methods["doi"].astype("string")
    method_key = first_metadata_by_key(methods, ["Source"], "method__")
    out = out.merge(method_key, on="Source", how="left", validate="many_to_one")

    source = out["Source"].astype("string")
    solubility_type = out.get("method__solubility_type", pd.Series(index=out.index, dtype="string")).astype("string")
    method = out.get("method__method", pd.Series(index=out.index, dtype="string")).astype("string")
    temperature_control = out.get("method__temperature_control", pd.Series(index=out.index, dtype="string")).astype("string")
    out["protocol_equilibrium"] = solubility_type.eq("equilibrium")
    out["protocol_method_reported"] = method.notna() & ~method.isin(["not_reported", "unknown"])
    out["protocol_temperature_controlled"] = temperature_control.eq("thermostated")
    # This is a transparent quality layer, not a claim that these conditions
    # make all measurements physically identical.
    out["controlled_eligible"] = (
        out["model_eligible"]
        & out["protocol_equilibrium"]
        & out["protocol_method_reported"]
        & out["protocol_temperature_controlled"]
    )

    solid_path = RAW_DIR / "BigSolDBv2.2_solid_forms.csv"
    solid = load_csv(solid_path)
    solid["Source"] = solid["doi"].astype("string")
    solid["solid_form_label"] = solid["solid_form_label"].astype("string")
    # Exact source/CAS/form matching is intentionally conservative. An empty
    # label is a missing designation, not evidence for a unique solid form.
    solid_key = first_metadata_by_key(solid, ["Source", "CAS", "solid_form_label"], "solid__")
    merge_keys = ["Source", "CAS", "solid_form_label"]
    out = out.merge(solid_key, on=merge_keys, how="left", validate="many_to_one")
    out["solid_form_profile_available"] = out["solid__solid_phase_control"].notna()
    out["solid_form_characterized"] = out["solid__solid_phase_control"].isin(
        ["xrd_before_after", "dsc_only", "xrd_before", "dsc_before_after", "dta_tga_only"]
    )
    out["source_id"] = source.fillna("__MISSING_SOURCE__")
    out["solid_form_id"] = out["solid_form_label"].fillna("__MISSING_SOLID_FORM__")
    return out


def merge_gamma(main: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    path = RAW_DIR / "BigSolDBv2.2_gamma.csv"
    gamma = load_csv(path)
    gamma["canonical_solute_smiles"] = gamma["SMILES_Solute"].map(__import__("src.data.canonicalize", fromlist=["canonicalize_smiles"]).canonicalize_smiles)
    gamma["canonical_solvent_smiles"] = gamma["SMILES_Solvent"].map(__import__("src.data.canonicalize", fromlist=["canonicalize_smiles"]).canonicalize_smiles)
    gamma["Source"] = gamma["Source"].astype("string")
    key = ["Source", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "solid_form_label"]
    gamma = gamma.drop_duplicates(key, keep="first")
    keep = key + [
        "melting_point_K",
        "melting_point_method",
        "fusion_enthalpy_kJ_mol",
        "fusion_enthalpy_source",
        "solid_phase_control",
        "Solubility_ideal(mole_fraction)",
        "gamma",
        "ln_gamma",
    ]
    gamma_small = gamma[[column for column in keep if column in gamma.columns]]
    out = main.merge(gamma_small, on=key, how="left", validate="many_to_one")
    thermo_columns = ["melting_point_K", "fusion_enthalpy_kJ_mol", "ln_gamma"]
    out["strict_thermo_eligible"] = out["model_eligible"] & out[thermo_columns].notna().all(axis=1)
    identity = validate_gamma_identity(gamma)
    return out, identity


def main() -> int:
    require_raw_files()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_csv(RAW_DIR / "BigSolDBv2.2.csv")
    canonical, invalid = canonicalize_main_frame(raw)
    canonical["solute_scaffold"] = canonical["canonical_solute_smiles"].map(murcko_or_acyclic)
    canonical["source_row_index"] = canonical.index.astype(int)
    canonical["log10_mole_fraction"] = pd.to_numeric(canonical["LogS(mole_fraction)"], errors="coerce")
    canonical["logS_Lsolvent"] = pd.to_numeric(canonical["LogS(mol/L)"], errors="coerce")
    x = pd.to_numeric(canonical["Solubility(mole_fraction)"], errors="coerce")
    t = pd.to_numeric(canonical["Temperature_K"], errors="coerce")
    canonical["valid_solute_smiles"] = canonical["canonical_solute_smiles"].notna()
    canonical["valid_solvent_smiles"] = canonical["canonical_solvent_smiles"].notna()
    canonical["valid_primary_target"] = np.isfinite(canonical["log10_mole_fraction"])
    canonical["valid_temperature"] = np.isfinite(t) & t.gt(0)
    canonical["mole_fraction_in_open_interval"] = x.gt(0) & x.lt(1)
    canonical["model_eligible"] = canonical[
        ["valid_solute_smiles", "valid_solvent_smiles", "valid_primary_target", "valid_temperature", "mole_fraction_in_open_interval"]
    ].all(axis=1)
    canonical["exclusion_reason"] = ""
    reason_map = {
        "valid_solute_smiles": "invalid_solute_smiles",
        "valid_solvent_smiles": "invalid_solvent_smiles",
        "valid_primary_target": "invalid_primary_target",
        "valid_temperature": "invalid_temperature",
        "mole_fraction_in_open_interval": "mole_fraction_not_in_(0,1)",
    }
    reasons = []
    for _, row in canonical.iterrows():
        reasons.append(";".join(reason for column, reason in reason_map.items() if not bool(row[column])))
    canonical["exclusion_reason"] = reasons
    canonical["solute_id"] = canonical["canonical_solute_smiles"].map(lambda value: key_digest("solute", value))
    canonical["solvent_id"] = canonical["canonical_solvent_smiles"].map(lambda value: key_digest("solvent", value))
    canonical["pair_id"] = canonical.apply(lambda row: key_digest("pair", row["canonical_solute_smiles"], row["canonical_solvent_smiles"]), axis=1)
    canonical["condition_id"] = canonical.apply(lambda row: key_digest("condition", row["pair_id"], row["Temperature_K"]), axis=1)
    canonical["sample_id"] = canonical.apply(
        lambda row: key_digest(
            "sample",
            row["source_row_index"],
            row["canonical_solute_smiles"],
            row["canonical_solvent_smiles"],
            row["Temperature_K"],
            row["Source"],
            row["solid_form_label"],
            row["Solubility(mole_fraction)"],
            length=32,
        ),
        axis=1,
    )
    canonical = merge_protocol_flags(canonical)
    canonical, gamma_identity = merge_gamma(canonical)
    canonical["dataset_layer"] = np.select(
        [canonical["strict_thermo_eligible"], canonical["controlled_eligible"], canonical["model_eligible"]],
        ["STRICT_THERMO", "CONTROLLED", "FULL"],
        default="INELIGIBLE",
    )

    # The source labels and supplied target columns remain untouched. Derived
    # columns are appended so every exclusion is inspectable.
    output = PROCESSED_DIR / "bigsoldb_v2_2_processed.csv"
    canonical.to_csv(output, index=False)
    invalid.to_csv(ROOT / "reports" / "invalid_smiles.csv", index=False)
    canonical.loc[canonical["model_eligible"]].to_csv(PROCESSED_DIR / "FULL.csv", index=False)
    canonical.loc[canonical["controlled_eligible"]].to_csv(PROCESSED_DIR / "CONTROLLED.csv", index=False)
    canonical.loc[canonical["strict_thermo_eligible"]].to_csv(PROCESSED_DIR / "STRICT_THERMO.csv", index=False)

    contract = {
        "raw_label_validation": validate_main_targets(raw),
        "gamma_identity_validation": gamma_identity,
        "n_rows_raw": int(len(raw)),
        "n_rows_processed": int(len(canonical)),
        "n_model_eligible": int(canonical["model_eligible"].sum()),
        "n_full": int(canonical["model_eligible"].sum()),
        "n_controlled": int(canonical["controlled_eligible"].sum()),
        "n_strict_thermo": int(canonical["strict_thermo_eligible"].sum()),
        "n_invalid_smiles_entries": int(len(invalid)),
        "filter_definitions": {
            "FULL": "valid canonical solute and solvent, finite T>0, primary x in open interval (0,1)",
            "CONTROLLED": "FULL plus equilibrium protocol, reported method, and thermostated temperature control",
            "STRICT_THERMO": "FULL plus exact gamma-file match with finite Tm, fusion enthalpy, and ln_gamma",
        },
    }
    contract["processed_schema_sha256"] = sha256_json(list(canonical.columns))
    write_json(PROCESSED_DIR / "dataset_contract.json", contract)
    print(f"Wrote {output}")
    print(pd.Series({
        "raw_rows": len(raw),
        "invalid_smiles_entries": len(invalid),
        "model_eligible": int(canonical["model_eligible"].sum()),
        "controlled": int(canonical["controlled_eligible"].sum()),
        "strict_thermo": int(canonical["strict_thermo_eligible"].sum()),
    }).to_string())
    print("gamma identity:", gamma_identity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
