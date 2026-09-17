"""Shared, leakage-aware utilities for the V6 experiments.

The V6 scripts deliberately reuse the V5 processed data, split manifests and
feature caches.  This module contains only the small pieces that are needed
to make the new HPO/ranking protocols auditable; it is not a second data
processing pipeline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data.io import PROCESSED_DIR
from src.features.molecules import MoleculeFeatureCache
from src.features.rich import (
    NumericMoleculeCache,
    TrainOnlyFeatureFilter,
    make_v5_feature_matrix,
)


V6_SEED = 20260916
V6_FEATURE_SET = "F"


def load_model_frame() -> pd.DataFrame:
    """Load the already processed, model-eligible V5 contract unchanged."""

    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    return frame.loc[frame["model_eligible"]].reset_index(drop=True)


def load_feature_caches(feature_set: str = V6_FEATURE_SET) -> dict:
    """Load the existing V5 caches required by a feature set."""

    feature_set = feature_set.upper()
    return {
        "molecule_cache": MoleculeFeatureCache.load(PROCESSED_DIR / "molecule_features"),
        "rdkit_cache": NumericMoleculeCache.load(PROCESSED_DIR / "rdkit_full_features")
        if feature_set in set("BCDEF")
        else None,
        "mordred_cache": NumericMoleculeCache.load(PROCESSED_DIR / "mordred_features")
        if feature_set in set("CDEF")
        else None,
        "maccs_cache": NumericMoleculeCache.load(PROCESSED_DIR / "maccs_features")
        if feature_set == "F"
        else None,
    }


def inner_group_split(
    outer_train: pd.DataFrame,
    *,
    validation_fraction: float = 0.2,
    seed: int = V6_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an outer-train frame by solute group, never by individual rows."""

    if "solute_id" not in outer_train.columns:
        raise KeyError("inner group split requires solute_id")
    groups = outer_train["solute_id"].astype(str).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    train, validation = next(splitter.split(np.zeros(len(outer_train)), groups=groups))
    train_groups = set(groups[train])
    validation_groups = set(groups[validation])
    if train_groups & validation_groups:
        raise AssertionError("inner train/validation solute groups overlap")
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


def cap_rows_per_group(
    frame: pd.DataFrame,
    *,
    group_column: str = "solute_id",
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Deterministically cap rows while retaining every scientific group.

    The cap is an HPO resource control only.  It never selects on the target:
    sorted sample IDs are sampled at evenly spaced positions within each
    group.  ``None`` or a non-positive value returns a copy of all rows.
    """

    if max_rows is None or max_rows <= 0 or len(frame) == 0:
        return frame.reset_index(drop=True).copy()
    if group_column not in frame.columns:
        raise KeyError(group_column)
    selected: list[int] = []
    work = frame.reset_index(drop=True)
    for _, group in work.groupby(group_column, sort=True):
        positions = group.index.to_numpy(dtype=np.int64)
        if len(positions) > max_rows:
            picks = np.linspace(0, len(positions) - 1, num=max_rows, dtype=np.int64)
            positions = positions[picks]
        selected.extend(positions.tolist())
    return work.iloc[sorted(selected)].reset_index(drop=True)


def base_feature_matrices(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    feature_set: str = V6_FEATURE_SET,
    caches: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], TrainOnlyFeatureFilter, dict]:
    """Build F features and fit the feature filter on ``train`` only."""

    caches = caches or load_feature_caches(feature_set)
    temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    temperature_stats = {"mean": float(np.nanmean(temperature)), "std": float(np.nanstd(temperature))}
    common = {
        **caches,
        "feature_set": feature_set,
        "include_pair_features": False,
        "temperature_stats": temperature_stats,
        "include_extra_temperature": False,
    }
    raw_train, names = make_v5_feature_matrix(train, **common)
    feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
    x_train = feature_filter.transform(raw_train)
    del raw_train
    raw_validation, _ = make_v5_feature_matrix(validation, **common)
    x_validation = feature_filter.transform(raw_validation)
    del raw_validation
    return x_train, x_validation, names, feature_filter, temperature_stats


def feature_schema_hash(feature_filter: TrainOnlyFeatureFilter) -> str:
    payload = {
        "kept_names": feature_filter.kept_names,
        "keep_indices": list(feature_filter.keep_indices),
        "missing_threshold": feature_filter.missing_threshold,
        "variance_threshold": feature_filter.variance_threshold,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def frame_ids_hash(frame: pd.DataFrame) -> str:
    values = frame["sample_id"].astype(str).sort_values().tolist()
    return sample_ids_hash(values)


def sample_ids_hash(values: Iterable[object]) -> str:
    values = sorted(str(value) for value in values)
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def normalized_temperature(values: Iterable[object]) -> np.ndarray:
    """Normalize temperatures for rank groups without changing the target."""

    return np.round(pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float), 8)


def rank_group_keys(frame: pd.DataFrame) -> pd.Series:
    """Return the exact solute + normalized-temperature ranking group key."""

    temperatures = normalized_temperature(frame["Temperature_K"])
    return frame["canonical_solute_smiles"].astype(str) + "|T=" + np.asarray(
        [f"{value:.8f}" for value in temperatures], dtype=object
    )


def validate_rank_groups(frame: pd.DataFrame, group_keys: Iterable[object]) -> dict[str, int]:
    """Check the CatBoostRanker grouping contract."""

    keys = pd.Series(list(group_keys), index=frame.index, dtype="string")
    if len(keys) != len(frame):
        raise ValueError("rank group key length mismatch")
    work = frame[["canonical_solute_smiles", "Temperature_K", "canonical_solvent_smiles"]].copy()
    work["_group"] = keys.to_numpy()
    group_sizes = work.groupby("_group", sort=False).size()
    solute_counts = work.groupby("_group", sort=False)["canonical_solute_smiles"].nunique()
    temperature_counts = work.assign(_temp=normalized_temperature(work["Temperature_K"])).groupby(
        "_group", sort=False
    )["_temp"].nunique()
    solvent_counts = work.groupby("_group", sort=False)["canonical_solvent_smiles"].nunique()
    if int(solute_counts.max()) > 1 or int(temperature_counts.max()) > 1:
        raise AssertionError("rank group crosses solute or temperature")
    if int(solvent_counts.max()) != int(group_sizes.max()):
        raise AssertionError("rank group contains duplicate solvent candidates")
    return {
        "n_groups": int(len(group_sizes)),
        "median_group_size": float(group_sizes.median()) if len(group_sizes) else float("nan"),
        "max_group_size": int(group_sizes.max()) if len(group_sizes) else 0,
        "min_group_size": int(group_sizes.min()) if len(group_sizes) else 0,
    }


def collapse_rank_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate solute/solvent/temperature rows by median target.

    This helper is for the Ranker track only.  Regression frames are never
    passed through it.
    """

    required = {
        "canonical_solute_smiles",
        "canonical_solvent_smiles",
        "Temperature_K",
        "log10_mole_fraction",
    }
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"missing rank duplicate columns: {sorted(missing)}")
    work = frame.copy()
    work["_temperature_normalized"] = normalized_temperature(work["Temperature_K"])
    keys = ["canonical_solute_smiles", "canonical_solvent_smiles", "_temperature_normalized"]
    numeric = pd.to_numeric(work["log10_mole_fraction"], errors="coerce")
    grouped = work.groupby(keys, sort=True, as_index=False, dropna=False)
    output = grouped.first()
    medians = work.assign(_target=numeric).groupby(keys, sort=True, dropna=False)["_target"].median().reset_index()
    output = output.drop(columns=["log10_mole_fraction"], errors="ignore").merge(medians, on=keys, how="left")
    output = output.rename(columns={"_target": "log10_mole_fraction"})
    output["Temperature_K"] = output["_temperature_normalized"]
    output = output.drop(columns=["_temperature_normalized"], errors="ignore")
    if output.duplicated(["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]).any():
        raise AssertionError("rank duplicate collapse did not produce unique keys")
    return output.reset_index(drop=True)


def rank_candidate_frame(frame: pd.DataFrame, *, min_candidates: int = 3) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Keep ranking groups with at least ``min_candidates`` distinct solvents."""

    work = frame.copy().reset_index(drop=True)
    work["_rank_group"] = rank_group_keys(work).to_numpy()
    validate_rank_groups(work, work["_rank_group"])
    counts = work.groupby("_rank_group", sort=False)["canonical_solvent_smiles"].nunique()
    keep_groups = set(counts[counts >= min_candidates].index)
    kept = work.loc[work["_rank_group"].isin(keep_groups)].reset_index(drop=True)
    return kept, {
        "n_groups_before": int(len(counts)),
        "n_groups_kept": int(len(keep_groups)),
        "n_rows_kept": int(len(kept)),
        "median_group_size": float(counts[counts >= min_candidates].median()) if keep_groups else float("nan"),
    }


def cap_rank_groups(frame: pd.DataFrame, *, max_groups: int | None = None) -> pd.DataFrame:
    """Target-free, deterministic group cap for CPU-only Ranker development."""

    work = frame.reset_index(drop=True).copy()
    if max_groups is None or max_groups <= 0:
        return work
    keys = rank_group_keys(work).astype(str)
    unique = np.asarray(sorted(keys.unique()), dtype=object)
    if len(unique) <= max_groups:
        return work
    selected_positions = np.linspace(0, len(unique) - 1, num=max_groups, dtype=np.int64)
    selected = set(unique[selected_positions].tolist())
    return work.loc[keys.isin(selected)].reset_index(drop=True)
