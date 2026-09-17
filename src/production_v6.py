"""V6 production bundle loader and prediction functions.

The regression prediction is the only value named ``predicted_log_mole_fraction``.
An optional CatBoostRanker produces a separate ``ranking_score`` column; when
the ranker is absent, ranks fall back to the regression prediction and are
explicitly labelled as such.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.data.io import PROCESSED_DIR
from src.data.targets import log_s_lsolvent_from_mole_fraction
from src.evaluation.similarity import similarity_profile
from src.features.physchem import PHYSICAL_PROPERTIES, load_physchem_table, make_v6_feature_matrix
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import NumericMoleculeCache, TrainOnlyFeatureFilter
from src.production import _canonical_input, _coverage_columns


@dataclass
class ProductionV6Artifacts:
    root: Path
    model: CatBoostRegressor
    ranker: CatBoostRanker | None
    feature_filter: TrainOnlyFeatureFilter
    ranker_feature_filter: TrainOnlyFeatureFilter | None
    config: dict
    molecule_cache: MoleculeFeatureCache
    rdkit_cache: NumericMoleculeCache | None
    mordred_cache: NumericMoleculeCache | None
    maccs_cache: NumericMoleculeCache | None
    training_frame: pd.DataFrame
    coverage: pd.DataFrame
    physical_table: pd.DataFrame | None


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_model(path: Path, cls):
    model = cls()
    model.load_model(str(path))
    return model


def load_production_artifacts(root: str | Path | None = None) -> ProductionV6Artifacts:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1] / "models" / "production_model_v6"
    config = _read_json(root / "config.json")
    feature_filter = TrainOnlyFeatureFilter.from_dict(_read_json(root / "feature_filter.json"))
    ranker_filter_path = root / "ranker_feature_filter.json"
    ranker_feature_filter = TrainOnlyFeatureFilter.from_dict(_read_json(ranker_filter_path)) if ranker_filter_path.is_file() else None
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    frame = frame.loc[frame["model_eligible"]].reset_index(drop=True)
    coverage_path = Path(config["coverage_report"])
    if not coverage_path.is_absolute():
        coverage_path = root.parents[1] / coverage_path
    coverage = pd.read_csv(coverage_path) if coverage_path.is_file() else pd.DataFrame()
    feature_set = config["feature_set"]
    physical_table = None
    if config.get("physical_stage", "P0") != "P0":
        physical_table = load_physchem_table(root / "solvent_physchem_v1.csv")
    ranker = _load_model(root / "ranker.cbm", CatBoostRanker) if config.get("deploy_ranker") else None
    return ProductionV6Artifacts(
        root=root,
        model=_load_model(root / "regressor.cbm", CatBoostRegressor),
        ranker=ranker,
        feature_filter=feature_filter,
        ranker_feature_filter=ranker_feature_filter,
        config=config,
        molecule_cache=MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features"),
        rdkit_cache=NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features") if feature_set in set("BCDEF") else None,
        mordred_cache=NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features") if feature_set in set("CDEF") else None,
        maccs_cache=NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features") if feature_set == "F" else None,
        training_frame=frame,
        coverage=coverage,
        physical_table=physical_table,
    )


def _feature_kwargs(artifacts: ProductionV6Artifacts, input_frame: pd.DataFrame) -> dict:
    return {
        "molecule_cache": artifacts.molecule_cache,
        "rdkit_cache": artifacts.rdkit_cache,
        "mordred_cache": artifacts.mordred_cache,
        "maccs_cache": artifacts.maccs_cache,
        "feature_set": artifacts.config["feature_set"],
        "temperature_stats": artifacts.config.get("temperature_stats"),
        "physical_table": artifacts.physical_table,
        "physical_stage": artifacts.config.get("physical_stage", "P0"),
        "allow_compute_missing": True,
    }


def _rank_columns(output: pd.DataFrame, artifacts: ProductionV6Artifacts, matrix: np.ndarray) -> pd.DataFrame:
    result = output.copy()
    if artifacts.ranker is not None:
        if artifacts.ranker_feature_filter is None:
            raise ValueError("ranker is enabled but ranker feature filter is missing")
        raw, names = make_v6_feature_matrix(result, **_feature_kwargs(artifacts, result))
        if names != list(artifacts.ranker_feature_filter.names):
            raise ValueError("production Ranker feature schema differs from its saved schema")
        rank_matrix = artifacts.ranker_feature_filter.transform(raw)
        score = np.asarray(artifacts.ranker.predict(rank_matrix), dtype=float)
        source = "CatBoostRanker"
    else:
        score = np.asarray(result["predicted_log_mole_fraction"], dtype=float)
        source = "regression_fallback"
    result["ranking_score"] = score
    result["ranking_score_source"] = source
    result["ranker_available"] = artifacts.ranker is not None
    result["_rank_group"] = result["canonical_solute_smiles"].astype(str) + "|T=" + np.round(
        result["Temperature_K"].to_numpy(dtype=float), 8
    ).astype(str)
    result["rank_within_solute_temperature"] = result.groupby("_rank_group", sort=False)["ranking_score"].rank(
        method="first", ascending=False
    ).astype(int)
    return result.drop(columns=["_rank_group"])


def predict_frame(frame: pd.DataFrame, artifacts: ProductionV6Artifacts) -> pd.DataFrame:
    input_frame = _canonical_input(frame)
    raw, names = make_v6_feature_matrix(input_frame, **_feature_kwargs(artifacts, input_frame))
    if names != list(artifacts.feature_filter.names):
        raise ValueError("production V6 feature schema differs from the saved training schema")
    x = artifacts.feature_filter.transform(raw)
    predicted_logx = np.asarray(artifacts.model.predict(x), dtype=float)
    output = input_frame.copy()
    output["predicted_log_mole_fraction"] = predicted_logx
    output["predicted_mole_fraction"] = np.power(10.0, predicted_logx)
    profile = similarity_profile(input_frame, artifacts.training_frame, artifacts.molecule_cache)
    output = output.merge(
        profile,
        on=["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles"],
        how="left",
        validate="one_to_one",
    )
    coverage = _coverage_columns(artifacts, output)
    output = pd.concat([output.reset_index(drop=True), coverage.reset_index(drop=True)], axis=1)
    output["applicability_score"] = output[["max_train_tanimoto_solute", "max_train_tanimoto_solvent"]].min(axis=1)

    configured_range = artifacts.config.get("temperature_range", {})
    training_temperature = pd.to_numeric(artifacts.training_frame["Temperature_K"], errors="coerce")
    training_min = float(training_temperature.min())
    training_max = float(training_temperature.max())
    physical_stage = artifacts.config.get("physical_stage", "P0")
    physical_properties = []
    if physical_stage != "P0":
        physical_properties = [
            property_name
            for property_name in PHYSICAL_PROPERTIES
            if property_name in artifacts.config.get("physical_properties", [])
        ]
    warnings: list[str] = []
    for row in output.itertuples(index=False):
        row_warnings: list[str] = []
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
        if row.Temperature_K < training_min:
            row_warnings.append("TEMPERATURE_BELOW_TRAINING_RANGE")
        if row.Temperature_K > training_max:
            row_warnings.append("TEMPERATURE_ABOVE_TRAINING_RANGE")
        temperature_c = row.Temperature_K - 273.15
        if configured_range.get("min") is not None and temperature_c < float(configured_range["min"]):
            row_warnings.append("TEMPERATURE_BELOW_CONFIGURED_RANGE")
        if configured_range.get("max") is not None and temperature_c > float(configured_range["max"]):
            row_warnings.append("TEMPERATURE_ABOVE_CONFIGURED_RANGE")
        if artifacts.physical_table is not None and physical_properties:
            property_row = artifacts.physical_table.loc[
                artifacts.physical_table["canonical_solvent_smiles"].astype(str) == str(row.canonical_solvent_smiles)
            ]
            if property_row.empty:
                row_warnings.append("MISSING_SOLVENT_PHYSICAL_TABLE_ROW")
            else:
                property_row = property_row.iloc[0]
                if any(pd.isna(pd.to_numeric(property_row[property_name], errors="coerce")) for property_name in physical_properties):
                    row_warnings.append("MISSING_SOLVENT_PHYSICAL_PROPERTY")
        warnings.append(";".join(row_warnings) if row_warnings else "OK")
    output["domain_warnings"] = warnings
    output = _rank_columns(output, artifacts, x)

    density = pd.to_numeric(output["solvent_density_g_ml"], errors="coerce") if "solvent_density_g_ml" in output else pd.Series(np.nan, index=output.index)
    mw = pd.to_numeric(output["solvent_mw_g_mol"], errors="coerce") if "solvent_mw_g_mol" in output else pd.Series(np.nan, index=output.index)
    if mw.isna().all():
        mw = output["canonical_solvent_smiles"].map(lambda value: float(Descriptors.MolWt(Chem.MolFromSmiles(value))))
    output["predicted_logS_Lsolvent"] = log_s_lsolvent_from_mole_fraction(
        np.clip(output["predicted_mole_fraction"].to_numpy(dtype=float), 1e-12, 1.0 - 1e-9),
        density.to_numpy(dtype=float),
        mw.to_numpy(dtype=float),
    )
    missing_log_s = ~np.isfinite(output["predicted_logS_Lsolvent"].to_numpy(dtype=float))
    output.loc[missing_log_s, "domain_warnings"] = output.loc[missing_log_s, "domain_warnings"].map(
        lambda value: f"{value};MISSING_SOLVENT_DENSITY" if value else "MISSING_SOLVENT_DENSITY"
    )
    return output
