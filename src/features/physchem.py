"""Auditable solvent physical-chemistry table and V6 feature appenders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix


PHYSICAL_PROPERTIES = (
    "dielectric_constant",
    "dipole_moment",
    "refractive_index_D25",
    "density",
    "kamlet_taft_alpha",
    "kamlet_taft_beta",
    "kamlet_taft_pi_star",
    "hansen_delta_D",
    "hansen_delta_P",
    "hansen_delta_H",
)
STAGES = {
    "P0": (),
    "P1": ("dielectric_constant", "dipole_moment", "refractive_index_D25", "density"),
    "P2": (
        "dielectric_constant",
        "dipole_moment",
        "refractive_index_D25",
        "density",
        "kamlet_taft_alpha",
        "kamlet_taft_beta",
        "kamlet_taft_pi_star",
    ),
    "P3": PHYSICAL_PROPERTIES,
    "P3+interaction": PHYSICAL_PROPERTIES,
}


def value_column(property_name: str) -> str:
    return property_name


def metadata_columns(property_name: str) -> list[str]:
    return [
        f"{property_name}_unit",
        f"{property_name}_reference_temperature_C",
        f"{property_name}_source",
        f"{property_name}_source_type",
    ]


def required_table_columns() -> list[str]:
    columns = ["canonical_solvent_smiles", "display_name"]
    for property_name in PHYSICAL_PROPERTIES:
        columns.append(value_column(property_name))
        columns.extend(metadata_columns(property_name))
    return columns


def load_physchem_table(path: str | Path) -> pd.DataFrame:
    """Load and validate the wide table without filling or estimating values."""

    table = pd.read_csv(path, low_memory=False)
    missing = set(required_table_columns()) - set(table.columns)
    if missing:
        raise ValueError(f"physical table missing columns: {sorted(missing)}")
    if table["canonical_solvent_smiles"].duplicated().any():
        raise ValueError("canonical solvent SMILES must be a unique primary key")
    for property_name in PHYSICAL_PROPERTIES:
        table[property_name] = pd.to_numeric(table[property_name], errors="coerce")
        finite = np.isfinite(table[property_name].to_numpy(dtype=float))
        for column in metadata_columns(property_name):
            if table.loc[finite, column].isna().any() or (table.loc[finite, column].astype(str).str.strip() == "").any():
                raise ValueError(f"finite {property_name} value has missing {column}")
        source_type = table.loc[finite, f"{property_name}_source_type"].astype(str)
        if source_type.str.contains("estimate|imput|nearest|model", case=False, regex=True).any():
            raise ValueError(f"fabricated/estimated source type found for {property_name}")
    return table


def validate_provenance_table(provenance: pd.DataFrame) -> None:
    required = {
        "canonical_solvent_smiles",
        "display_name",
        "property_name",
        "value",
        "unit",
        "reference_temperature_C",
        "source_reference",
        "source_type",
    }
    missing = required - set(provenance.columns)
    if missing:
        raise ValueError(f"provenance table missing columns: {sorted(missing)}")
    if provenance.duplicated(["canonical_solvent_smiles", "property_name"]).any():
        raise ValueError("provenance must have one row per solvent/property")
    finite = pd.to_numeric(provenance["value"], errors="coerce").notna()
    for column in ("unit", "reference_temperature_C", "source_reference", "source_type"):
        if provenance.loc[finite, column].astype(str).str.strip().eq("").any():
            raise ValueError(f"finite provenance value has empty {column}")
    if provenance.loc[finite, "source_type"].astype(str).str.contains("estimate|imput|nearest|model", case=False, regex=True).any():
        raise ValueError("fabricated/estimated provenance value found")


def physical_coverage(table: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    total = len(table)
    for property_name in PHYSICAL_PROPERTIES:
        n = int(pd.to_numeric(table[property_name], errors="coerce").notna().sum())
        result[property_name] = {"n_finite": n, "n_total": total, "coverage": n / total if total else float("nan")}
    return result


def physical_matrix(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    *,
    stage: str,
    molecule_cache: MoleculeFeatureCache | None = None,
) -> tuple[np.ndarray, list[str]]:
    stage = stage.strip()
    if stage not in STAGES:
        raise ValueError(f"unknown physical stage: {stage}")
    names = [f"solvent_{property_name}" for property_name in STAGES[stage] if property_name in PHYSICAL_PROPERTIES]
    if not names:
        return np.empty((len(frame), 0), dtype=np.float32), []
    indexed = table.set_index("canonical_solvent_smiles")
    solvent_values = frame["canonical_solvent_smiles"].astype(str)
    columns = []
    for property_name in STAGES[stage]:
        values = pd.to_numeric(indexed.reindex(solvent_values)[property_name], errors="coerce").to_numpy(dtype=np.float32)
        columns.append(values)
    matrix = np.column_stack(columns).astype(np.float32)
    if stage == "P3+interaction":
        if molecule_cache is None:
            raise ValueError("P3+interaction requires the existing molecule cache")
        solute_desc = molecule_cache.descriptors_for(frame["canonical_solute_smiles"].astype(str), allow_compute_missing=True)
        solvent = indexed.reindex(solvent_values)
        dielectric = pd.to_numeric(solvent["dielectric_constant"], errors="coerce").to_numpy(dtype=np.float32)
        beta = pd.to_numeric(solvent["kamlet_taft_beta"], errors="coerce").to_numpy(dtype=np.float32)
        alpha = pd.to_numeric(solvent["kamlet_taft_alpha"], errors="coerce").to_numpy(dtype=np.float32)
        pi_star = pd.to_numeric(solvent["kamlet_taft_pi_star"], errors="coerce").to_numpy(dtype=np.float32)
        interaction = np.column_stack(
            [
                solute_desc[:, 1] * dielectric,
                solute_desc[:, 3] * beta,
                solute_desc[:, 4] * alpha,
                solute_desc[:, 2] * pi_star,
            ]
        ).astype(np.float32)
        matrix = np.column_stack([matrix, interaction]).astype(np.float32)
        names.extend(
            [
                "interaction_solute_LogP_x_solvent_dielectric",
                "interaction_solute_HBD_x_solvent_KT_beta",
                "interaction_solute_HBA_x_solvent_KT_alpha",
                "interaction_solute_TPSA_x_solvent_KT_pi_star",
            ]
        )
    return matrix, names


def make_v6_feature_matrix(
    frame: pd.DataFrame,
    *,
    molecule_cache: MoleculeFeatureCache,
    rdkit_cache: NumericMoleculeCache | None = None,
    mordred_cache: NumericMoleculeCache | None = None,
    maccs_cache: NumericMoleculeCache | None = None,
    feature_set: str = "F",
    temperature_stats: dict | None = None,
    physical_table: pd.DataFrame | None = None,
    physical_stage: str = "P0",
    allow_compute_missing: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Reuse V5 F features and append only the explicitly selected P-stage."""

    base, names = make_v5_feature_matrix(
        frame,
        molecule_cache=molecule_cache,
        rdkit_cache=rdkit_cache,
        mordred_cache=mordred_cache,
        maccs_cache=maccs_cache,
        feature_set=feature_set,
        include_pair_features=False,
        temperature_stats=temperature_stats,
        include_extra_temperature=False,
        allow_compute_missing=allow_compute_missing,
    )
    if physical_stage == "P0":
        return base, names
    if physical_table is None:
        raise ValueError("physical table is required for P1/P2/P3 stages")
    extra, extra_names = physical_matrix(
        frame,
        physical_table,
        stage=physical_stage,
        molecule_cache=molecule_cache,
    )
    return np.column_stack([base, extra]).astype(np.float32), names + extra_names


@dataclass(frozen=True)
class V6FeatureBundle:
    """Small container used by production and tests to enforce fallback semantics."""

    model: object
    ranker: object | None
    feature_filter: TrainOnlyFeatureFilter

    def predict_regression(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(matrix), dtype=float)

    def rank_or_none(self, matrix: np.ndarray) -> np.ndarray | None:
        if self.ranker is None:
            return None
        return np.asarray(self.ranker.predict(matrix), dtype=float)
