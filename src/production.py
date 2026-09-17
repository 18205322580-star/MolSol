"""Shared loading and prediction logic for the known-solvent production tool."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.data.canonicalize import canonicalize_smiles
from src.data.io import PROCESSED_DIR
from src.data.targets import log_s_lsolvent_from_mole_fraction
from src.evaluation.similarity import similarity_profile
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter, make_v5_feature_matrix


@dataclass
class ProductionArtifacts:
    root: Path
    model: object
    feature_filter: TrainOnlyFeatureFilter
    config: dict
    molecule_cache: MoleculeFeatureCache
    rdkit_cache: NumericMoleculeCache | None
    mordred_cache: NumericMoleculeCache | None
    maccs_cache: NumericMoleculeCache | None
    training_frame: pd.DataFrame
    coverage: pd.DataFrame


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_production_artifacts(root: str | Path | None = None) -> ProductionArtifacts:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1] / "models" / "production_model"
    config = _read_json(root / "config.json")
    feature_filter = TrainOnlyFeatureFilter.from_dict(_read_json(root / "feature_filter.json"))
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    coverage_path = Path(config.get("coverage_report", "reports/solvent_coverage.csv"))
    if not coverage_path.is_absolute():
        coverage_path = root.parents[1] / coverage_path
    coverage = pd.read_csv(coverage_path) if coverage_path.is_file() else pd.DataFrame()
    feature_set = config["feature_set"]
    return ProductionArtifacts(
        root=root,
        model=joblib.load(root / "model.joblib"),
        feature_filter=feature_filter,
        config=config,
        molecule_cache=MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features"),
        rdkit_cache=NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features") if feature_set in set("BCDEF") else None,
        mordred_cache=NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features") if feature_set in set("CDEF") else None,
        maccs_cache=NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features") if feature_set == "F" else None,
        training_frame=frame,
        coverage=coverage,
    )


def _canonical_input(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    if "temperature_K" not in output and "Temperature_K" in output:
        output["temperature_K"] = output["Temperature_K"]
    if "temperature_C" not in output and "Temperature_C" in output:
        output["temperature_C"] = output["Temperature_C"]
    solute_column = "solute_smiles" if "solute_smiles" in output.columns else "solute"
    solvent_column = "solvent_smiles" if "solvent_smiles" in output.columns else "solvent"
    if solute_column not in output or solvent_column not in output:
        raise ValueError("input requires solute_smiles and solvent_smiles")
    output["canonical_solute_smiles"] = output[solute_column].map(canonicalize_smiles)
    output["canonical_solvent_smiles"] = output[solvent_column].map(canonicalize_smiles)
    invalid = output["canonical_solute_smiles"].isna() | output["canonical_solvent_smiles"].isna()
    if invalid.any():
        bad = output.index[invalid].tolist()[:10]
        raise ValueError(f"invalid solute/solvent SMILES at input rows {bad}")
    if "temperature_K" not in output:
        if "temperature_C" not in output:
            raise ValueError("input requires temperature_C or temperature_K")
        output["temperature_K"] = pd.to_numeric(output["temperature_C"], errors="coerce") + 273.15
    output["Temperature_K"] = pd.to_numeric(output["temperature_K"], errors="coerce")
    if output["Temperature_K"].isna().any() or (output["Temperature_K"] <= 0).any():
        raise ValueError("temperature must be finite and greater than 0 K")
    output["sample_id"] = output.get("sample_id", pd.Series([f"input_{i}" for i in range(len(output))], index=output.index))
    output["solvent_id"] = output["canonical_solvent_smiles"].map(lambda value: f"solvent:{value}")
    return output.reset_index(drop=True)


def _coverage_columns(artifacts: ProductionArtifacts, frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    if artifacts.coverage.empty:
        result["coverage_rows"] = np.nan
        result["coverage_unique_solutes"] = np.nan
        result["coverage_temperature_min_K"] = np.nan
        result["coverage_temperature_max_K"] = np.nan
        result["meets_default_coverage"] = False
        result["coverage_solvent_name"] = ""
        return result
    coverage = artifacts.coverage.copy()
    coverage["SMILES"] = coverage["SMILES"].astype(str)
    coverage = coverage.drop_duplicates("SMILES").set_index("SMILES")
    values = frame["canonical_solvent_smiles"].astype(str)
    for source, target in (
        ("rows", "coverage_rows"),
        ("unique_solutes", "coverage_unique_solutes"),
        ("temperature_min_K", "coverage_temperature_min_K"),
        ("temperature_max_K", "coverage_temperature_max_K"),
        ("meets_default_coverage", "meets_default_coverage"),
        ("solvent", "coverage_solvent_name"),
    ):
        mapped = values.map(coverage[source]) if source in coverage else pd.Series(np.nan, index=frame.index)
        result[target] = mapped.to_numpy()
    result["meets_default_coverage"] = result["meets_default_coverage"].map(
        lambda value: bool(value) if pd.notna(value) else False
    )
    return result


def predict_frame(frame: pd.DataFrame, artifacts: ProductionArtifacts) -> pd.DataFrame:
    """Predict primary log mole fraction plus applicability warnings."""

    input_frame = _canonical_input(frame)
    config = artifacts.config
    feature_set = config["feature_set"]
    common = {
        "molecule_cache": artifacts.molecule_cache,
        "rdkit_cache": artifacts.rdkit_cache,
        "mordred_cache": artifacts.mordred_cache,
        "maccs_cache": artifacts.maccs_cache,
        "feature_set": feature_set,
        "include_pair_features": bool(config.get("include_pair_features", False)),
        "temperature_stats": config.get("temperature_stats"),
        "include_extra_temperature": bool(config.get("include_extra_temperature", False)),
        "allow_compute_missing": True,
    }
    raw, names = make_v5_feature_matrix(input_frame, **common)
    expected_names = list(artifacts.feature_filter.names)
    if names != expected_names:
        raise ValueError("production feature schema differs from the saved training schema")
    x = artifacts.feature_filter.transform(raw)
    predicted_logx = np.asarray(artifacts.model.predict(x), dtype=float)
    output = input_frame.copy()
    output["predicted_log_mole_fraction"] = predicted_logx
    output["predicted_mole_fraction"] = np.power(10.0, predicted_logx)
    profile = similarity_profile(input_frame, artifacts.training_frame, artifacts.molecule_cache)
    output = output.merge(profile, on=["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles"], how="left", validate="one_to_one")
    coverage = _coverage_columns(artifacts, output)
    output = pd.concat([output.reset_index(drop=True), coverage.reset_index(drop=True)], axis=1)
    output["applicability_score"] = output[["max_train_tanimoto_solute", "max_train_tanimoto_solvent"]].min(axis=1)
    warnings: list[str] = []
    training_temperature = pd.to_numeric(artifacts.training_frame["Temperature_K"], errors="coerce")
    training_min_temperature = float(training_temperature.min())
    training_max_temperature = float(training_temperature.max())
    for row in output.itertuples(index=False):
        row_warnings = []
        if row.max_train_tanimoto_solute < 0.4:
            row_warnings.append("LOW_SOLUTE_SIMILARITY")
        elif row.max_train_tanimoto_solute < 0.6:
            row_warnings.append("MODERATE_SOLUTE_SIMILARITY")
        if row.max_train_tanimoto_solvent < 0.6:
            row_warnings.append("LOW_SOLVENT_SIMILARITY")
        if not (0.0 < row.predicted_mole_fraction < 1.0):
            row_warnings.append("PREDICTED_MOLE_FRACTION_OUTSIDE_0_1")
        if not row.meets_default_coverage:
            row_warnings.append("LOW_SOLVENT_COVERAGE")
        if np.isfinite(row.coverage_temperature_min_K) and row.Temperature_K < row.coverage_temperature_min_K:
            row_warnings.append("TEMPERATURE_BELOW_SOLVENT_RANGE")
        if np.isfinite(row.coverage_temperature_max_K) and row.Temperature_K > row.coverage_temperature_max_K:
            row_warnings.append("TEMPERATURE_ABOVE_SOLVENT_RANGE")
        if row.Temperature_K < training_min_temperature:
            row_warnings.append("TEMPERATURE_BELOW_TRAINING_RANGE")
        if row.Temperature_K > training_max_temperature:
            row_warnings.append("TEMPERATURE_ABOVE_TRAINING_RANGE")
        configured_range = config.get("temperature_range", {})
        temperature_c = row.Temperature_K - 273.15
        if configured_range.get("min") is not None and temperature_c < float(configured_range["min"]):
            row_warnings.append("TEMPERATURE_BELOW_CONFIGURED_RANGE")
        if configured_range.get("max") is not None and temperature_c > float(configured_range["max"]):
            row_warnings.append("TEMPERATURE_ABOVE_CONFIGURED_RANGE")
        warnings.append(";".join(row_warnings) if row_warnings else "OK")
    output["domain_warnings"] = warnings

    density = (
        pd.to_numeric(output["solvent_density_g_ml"], errors="coerce")
        if "solvent_density_g_ml" in output
        else pd.Series(np.nan, index=output.index)
    )
    mw = (
        pd.to_numeric(output["solvent_mw_g_mol"], errors="coerce")
        if "solvent_mw_g_mol" in output
        else pd.Series(np.nan, index=output.index)
    )
    if mw.isna().all():
        mw = output["canonical_solvent_smiles"].map(lambda value: float(Descriptors.MolWt(Chem.MolFromSmiles(value))))
    output["predicted_logS_Lsolvent"] = log_s_lsolvent_from_mole_fraction(
        np.clip(output["predicted_mole_fraction"].to_numpy(dtype=float), 1e-12, 1.0 - 1e-9),
        density.to_numpy(dtype=float),
        mw.to_numpy(dtype=float),
    )
    output.loc[~np.isfinite(output["predicted_logS_Lsolvent"]), "domain_warnings"] = output.loc[
        ~np.isfinite(output["predicted_logS_Lsolvent"]), "domain_warnings"
    ].map(lambda value: f"{value};MISSING_SOLVENT_DENSITY" if value else "MISSING_SOLVENT_DENSITY")
    return output
