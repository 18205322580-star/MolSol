"""Leakage-safe, manifest-backed benchmark split construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .io import SPLITS_DIR, sha256_json, write_json


def processed_hash(frame: pd.DataFrame) -> str:
    """Hash stable source identity plus targets and grouping columns."""

    columns = [
        column
        for column in [
            "sample_id",
            "canonical_solute_smiles",
            "canonical_solvent_smiles",
            "Temperature_K",
            "Source",
            "LogS(mole_fraction)",
            "LogS(mol/L)",
            "solid_form_label",
        ]
        if column in frame.columns
    ]
    records = frame[columns].fillna("__NA__").astype(str).to_dict(orient="records")
    return sha256_json(records)


def _ids(frame: pd.DataFrame, indices: np.ndarray) -> list[str]:
    return frame.iloc[indices]["sample_id"].astype(str).tolist()


def _group_cv(frame: pd.DataFrame, group_column: str, n_folds: int, seed: int, val_fraction: float) -> list[dict]:
    groups = frame[group_column].astype(str).to_numpy()
    sample_ids = frame["sample_id"].astype(str).to_numpy()
    dummy = np.zeros(len(frame))
    outer = GroupKFold(n_splits=n_folds)
    folds = []
    for fold, (outer_train, test) in enumerate(outer.split(dummy, groups=groups)):
        val_split = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed + fold)
        train_rel, val_rel = next(val_split.split(outer_train, groups=groups[outer_train]))
        train = outer_train[train_rel]
        val = outer_train[val_rel]
        folds.append(
            {
                "fold": fold,
                "train_sample_ids": sorted(sample_ids[train].tolist()),
                "val_sample_ids": sorted(sample_ids[val].tolist()),
                "test_sample_ids": sorted(sample_ids[test].tolist()),
                "excluded_sample_ids": [],
            }
        )
    return folds


def _partition_groups(values: np.ndarray, seed: int, fold: int, val_fraction: float = 0.2, test_fraction: float = 0.2) -> dict[str, set[str]]:
    unique = np.asarray(sorted(set(values.tolist())), dtype=object)
    rng = np.random.default_rng(seed + 1009 * fold)
    rng.shuffle(unique)
    n_test = max(1, int(round(len(unique) * test_fraction)))
    n_val = max(1, int(round(len(unique) * val_fraction)))
    if n_test + n_val >= len(unique):
        n_test = max(1, len(unique) // 5)
        n_val = max(1, len(unique) // 5)
    return {
        "test": set(map(str, unique[:n_test])),
        "val": set(map(str, unique[n_test : n_test + n_val])),
        "train": set(map(str, unique[n_test + n_val :])),
    }


def _double_cold(frame: pd.DataFrame, seed: int, n_folds: int) -> list[dict]:
    solutes = frame["solute_id"].astype(str).to_numpy()
    solvents = frame["solvent_id"].astype(str).to_numpy()
    sample_ids = frame["sample_id"].astype(str).to_numpy()
    folds = []
    for fold in range(n_folds):
        sp = _partition_groups(solutes, seed, fold)
        vp = _partition_groups(solvents, seed + 17, fold)
        train_mask = np.array([(s in sp["train"] and v in vp["train"]) for s, v in zip(solutes, solvents)])
        val_mask = np.array([(s in sp["val"] and v in vp["val"]) for s, v in zip(solutes, solvents)])
        test_mask = np.array([(s in sp["test"] and v in vp["test"]) for s, v in zip(solutes, solvents)])
        assigned = train_mask | val_mask | test_mask
        folds.append(
            {
                "fold": fold,
                "train_sample_ids": sorted(sample_ids[train_mask].tolist()),
                "val_sample_ids": sorted(sample_ids[val_mask].tolist()),
                "test_sample_ids": sorted(sample_ids[test_mask].tolist()),
                "excluded_sample_ids": sorted(sample_ids[~assigned].tolist()),
                "group_partitions": {
                    "solute": {key: sorted(value) for key, value in sp.items()},
                    "solvent": {key: sorted(value) for key, value in vp.items()},
                },
            }
        )
    return folds


def make_new_source_manifest(
    frame: pd.DataFrame,
    old_source_ids: set[str],
    *,
    seed: int = 20260916,
    val_fraction: float = 0.2,
) -> dict:
    """Hold out v2.2 sources absent from a verified v2.0 source set."""

    sources = frame["source_id"].astype(str)
    new_mask = ~sources.isin(old_source_ids)
    old_mask = ~new_mask
    if not new_mask.any() or not old_mask.any():
        raise ValueError("new-source holdout requires both old-source and new-source rows")
    old_indices = np.flatnonzero(old_mask.to_numpy())
    old_groups = sources.iloc[old_indices].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_rel, val_rel = next(splitter.split(old_indices, groups=old_groups))
    sample_ids = frame["sample_id"].astype(str).to_numpy()
    fold = {
        "fold": 0,
        "train_sample_ids": sorted(sample_ids[old_indices[train_rel]].tolist()),
        "val_sample_ids": sorted(sample_ids[old_indices[val_rel]].tolist()),
        "test_sample_ids": sorted(sample_ids[new_mask.to_numpy()].tolist()),
        "excluded_sample_ids": [],
    }
    manifest = {
        "manifest_version": 1,
        "benchmark": "new_source_holdout",
        "dataset_version": "BigSolDB 2.2",
        "processed_hash": processed_hash(frame),
        "seed": seed,
        "n_folds": 1,
        "grouping_key": "Source; test sources absent from verified BigSolDB 2.0 source IDs",
        "old_source_count": len(old_source_ids),
        "new_source_count": int(sources.loc[new_mask].nunique()),
        "folds": [fold],
    }
    manifest["manifest_hash"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_hash"})
    return manifest


def make_manifest(
    frame: pd.DataFrame,
    name: str,
    *,
    group_column: str | None,
    n_folds: int = 5,
    seed: int = 20260916,
    val_fraction: float = 0.2,
) -> dict:
    if frame["sample_id"].duplicated().any():
        raise ValueError("sample_id is not unique; stable IDs are required before split generation")
    if name == "double_cold":
        folds = _double_cold(frame, seed, n_folds)
        grouping_key = "solute_id x solvent_id, same-quadrant train/val/test"
    else:
        if group_column is None or group_column not in frame.columns:
            raise KeyError(f"missing grouping column for {name}: {group_column}")
        folds = _group_cv(frame, group_column, n_folds, seed, val_fraction)
        grouping_key = group_column
    manifest = {
        "manifest_version": 1,
        "benchmark": name,
        "dataset_version": "BigSolDB 2.2",
        "processed_hash": processed_hash(frame),
        "seed": seed,
        "n_folds": n_folds,
        "grouping_key": grouping_key,
        "folds": folds,
    }
    manifest["manifest_hash"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_hash"})
    return manifest


def save_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("manifest_hash") != manifest.get("manifest_hash"):
            raise FileExistsError(f"refusing to overwrite existing split manifest: {path}")
        return
    write_json(path, manifest)


def verify_manifest(frame: pd.DataFrame, manifest: dict) -> None:
    if processed_hash(frame) != manifest["processed_hash"]:
        raise ValueError("processed data hash changed; refusing to load old split manifest")
    all_ids = set(frame["sample_id"].astype(str))
    for fold in manifest["folds"]:
        sets = [set(fold[key]) for key in ("train_sample_ids", "val_sample_ids", "test_sample_ids", "excluded_sample_ids")]
        if any(len(values) != len(fold[key]) for values, key in zip(sets, ("train_sample_ids", "val_sample_ids", "test_sample_ids", "excluded_sample_ids"))):
            raise ValueError(f"duplicate sample IDs within split fold {fold['fold']}")
        if set.union(*sets) != all_ids:
            raise ValueError(f"split fold {fold['fold']} does not partition the processed dataset")
        for left in range(len(sets)):
            for right in range(left + 1, len(sets)):
                if sets[left] & sets[right]:
                    raise ValueError(f"split overlap in fold {fold['fold']}")


def fold_indices(frame: pd.DataFrame, manifest: dict, fold: int, *, verify: bool = True) -> dict[str, np.ndarray]:
    if verify:
        verify_manifest(frame, manifest)
    selected = manifest["folds"][fold]
    positions = {value: index for index, value in enumerate(frame["sample_id"].astype(str))}
    return {
        key.removesuffix("_sample_ids"): np.asarray([positions[value] for value in selected[key]], dtype=np.int64)
        for key in ("train_sample_ids", "val_sample_ids", "test_sample_ids", "excluded_sample_ids")
    }
