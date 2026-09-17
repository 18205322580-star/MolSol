"""RDKit canonicalization with an explicit failure ledger."""

from __future__ import annotations

from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger


RDLogger.DisableLog("rdApp.error")


CANONICALIZATION_RULE = "Chem.MolFromSmiles -> MolToSmiles(isomericSmiles=True, canonical=True)"


def canonicalize_smiles(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def canonicalize_main_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add canonical columns and return (frame, invalid_smiles_ledger)."""

    out = frame.copy()
    out["canonical_solute_smiles"] = out["SMILES_Solute"].map(canonicalize_smiles)
    out["canonical_solvent_smiles"] = out["SMILES_Solvent"].map(canonicalize_smiles)
    failures: list[dict[str, Any]] = []
    for index, row in out.iterrows():
        for role, original, canonical in (
            ("solute", row.get("SMILES_Solute"), row.get("canonical_solute_smiles")),
            ("solvent", row.get("SMILES_Solvent"), row.get("canonical_solvent_smiles")),
        ):
            if pd.notna(original) and pd.isna(canonical):
                failures.append(
                    {
                        "row_index": int(index),
                        "role": role,
                        "original_smiles": str(original),
                        "Compound_Name": row.get("Compound_Name"),
                        "Solvent": row.get("Solvent"),
                        "Source": row.get("Source"),
                    }
                )
    return out, pd.DataFrame(failures)
