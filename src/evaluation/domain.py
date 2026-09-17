"""Train-only chemical-domain similarity diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.molecules import MoleculeFeatureCache


def max_train_tanimoto(test_smiles: pd.Series, train_smiles: pd.Series, cache: MoleculeFeatureCache) -> np.ndarray:
    train_unique = sorted(set(train_smiles.dropna().astype(str)))
    if not train_unique:
        return np.full(len(test_smiles), np.nan, dtype=float)
    reference = np.vstack([cache.lookup(smiles)[1] for smiles in train_unique]).astype(np.float32)
    reference_counts = reference.sum(axis=1)
    unique_test = sorted(set(test_smiles.dropna().astype(str)))
    best_by_smiles: dict[str, float] = {}
    for start in range(0, len(unique_test), 4096):
        batch_smiles = unique_test[start : start + 4096]
        query = np.vstack([cache.lookup(smiles)[1] for smiles in batch_smiles]).astype(np.float32)
        intersection = query @ reference.T
        union = query.sum(axis=1, keepdims=True) + reference_counts[None, :] - intersection
        with np.errstate(divide="ignore", invalid="ignore"):
            similarities = intersection / union
        similarities[union == 0] = 1.0
        best = np.nanmax(similarities, axis=1)
        best_by_smiles.update({smiles: float(value) for smiles, value in zip(batch_smiles, best)})
    return np.asarray([best_by_smiles.get(str(smiles), np.nan) for smiles in test_smiles], dtype=float)


def domain_similarity_table(
    test_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cache: MoleculeFeatureCache,
    *,
    role: str,
) -> pd.DataFrame:
    if role not in {"solute", "solvent"}:
        raise ValueError(role)
    column = f"canonical_{role}_smiles"
    result = test_frame[["sample_id", column]].copy()
    result["max_train_tanimoto"] = max_train_tanimoto(test_frame[column], train_frame[column], cache)
    result["true_target"] = y_true
    result["predicted_target"] = y_pred
    result["absolute_error"] = np.abs(y_true - y_pred)
    result["role"] = role
    return result


def summarize_domain_similarity(table: pd.DataFrame, bins: tuple[float, ...] = (0.0, 0.4, 0.6, 0.8, 0.9, 1.000001)) -> pd.DataFrame:
    labels = [f"[{left:.1f},{right:.1f})" for left, right in zip(bins[:-1], bins[1:])]
    work = table.copy()
    work["similarity_bin"] = pd.cut(work["max_train_tanimoto"], bins=bins, labels=labels, right=False, include_lowest=True)
    summary = work.groupby("similarity_bin", observed=False).agg(
        n=("sample_id", "size"),
        RMSE=("absolute_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        MAE=("absolute_error", "mean"),
    ).reset_index()
    return summary
