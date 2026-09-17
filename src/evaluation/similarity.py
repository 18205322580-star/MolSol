"""Similarity-aware baselines and low-capacity residual corrections for lab screening."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.molecules import MoleculeFeatureCache


def tanimoto_matrix(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute a dense Tanimoto matrix for binary fingerprint rows."""

    query = np.asarray(query, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    intersection = query @ reference.T
    union = query.sum(axis=1, keepdims=True) + reference.sum(axis=1)[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        result = intersection / union
    result[union == 0] = 1.0
    return result


def _unique_fingerprints(smiles: pd.Series, cache: MoleculeFeatureCache) -> tuple[list[str], np.ndarray]:
    unique = sorted(set(smiles.dropna().astype(str)))
    return unique, cache.fingerprints_for(unique, allow_compute_missing=True).astype(np.float32)


def similarity_profile(
    query_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    cache: MoleculeFeatureCache,
) -> pd.DataFrame:
    """Return max train Tanimoto for both molecular roles, including novel queries."""

    output = query_frame[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles"]].copy()
    for role in ("solute", "solvent"):
        column = f"canonical_{role}_smiles"
        train_smiles, train_fp = _unique_fingerprints(train_frame[column], cache)
        query_smiles, query_fp = _unique_fingerprints(query_frame[column], cache)
        similarities = tanimoto_matrix(query_fp, train_fp)
        best = {smile: float(np.max(row)) for smile, row in zip(query_smiles, similarities)}
        output[f"max_train_tanimoto_{role}"] = [best.get(str(value), np.nan) for value in query_frame[column]]
    output["max_train_tanimoto_min"] = output[
        ["max_train_tanimoto_solute", "max_train_tanimoto_solvent"]
    ].min(axis=1)
    output["max_train_tanimoto_mean"] = output[
        ["max_train_tanimoto_solute", "max_train_tanimoto_solvent"]
    ].mean(axis=1)
    return output


def _top_unique_indices(query_fp: np.ndarray, reference_fp: np.ndarray, n: int) -> np.ndarray:
    similarities = tanimoto_matrix(query_fp[None, :], reference_fp)[0]
    return np.argsort(-similarities, kind="stable")[: min(n, len(similarities))]


def similarity_knn_predict(
    query_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    cache: MoleculeFeatureCache,
    *,
    k: int = 8,
    candidate_unique: int = 8,
    solute_weight: float = 0.65,
    solvent_weight: float = 0.25,
    temperature_weight: float = 0.10,
    temperature_scale_K: float = 25.0,
) -> np.ndarray:
    """Predict by a small chemistry-neighborhood search.

    Exact known-solvent rows are preferred; unseen solvents fall back to the
    nearest solvent neighborhoods. This is a diagnostic baseline, not a claim
    that molecular similarity is a complete solubility model.
    """

    train = train_frame.reset_index(drop=True)
    query = query_frame.reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=float)
    if len(train) != len(y_train):
        raise ValueError("training frame and target length mismatch")
    solute_values, solute_fp = _unique_fingerprints(train["canonical_solute_smiles"], cache)
    solvent_values, solvent_fp = _unique_fingerprints(train["canonical_solvent_smiles"], cache)
    solute_index = {value: index for index, value in enumerate(solute_values)}
    solvent_index = {value: index for index, value in enumerate(solvent_values)}
    train_solute_ids = np.asarray([solute_index[str(value)] for value in train["canonical_solute_smiles"]], dtype=np.int64)
    train_solvent_ids = np.asarray([solvent_index[str(value)] for value in train["canonical_solvent_smiles"]], dtype=np.int64)
    rows_by_solute = {value: np.flatnonzero(train_solute_ids == index) for index, value in enumerate(solute_values)}
    rows_by_solvent = {value: np.flatnonzero(train_solvent_ids == index) for index, value in enumerate(solvent_values)}
    query_solute_values = sorted(set(query["canonical_solute_smiles"].astype(str)))
    query_solvent_values = sorted(set(query["canonical_solvent_smiles"].astype(str)))
    query_solute_similarity = {
        value: tanimoto_matrix(cache.fingerprints_for([value], allow_compute_missing=True).astype(np.float32), solute_fp)[0]
        for value in query_solute_values
    }
    query_solvent_similarity = {
        value: tanimoto_matrix(cache.fingerprints_for([value], allow_compute_missing=True).astype(np.float32), solvent_fp)[0]
        for value in query_solvent_values
    }
    train_temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    query_temperature = pd.to_numeric(query["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    predictions = np.full(len(query), np.nan, dtype=float)

    for row_number, row in query.iterrows():
        solute = str(row["canonical_solute_smiles"])
        solvent = str(row["canonical_solvent_smiles"])
        solute_sim = query_solute_similarity[solute]
        solvent_sim = query_solvent_similarity[solvent]
        top_solutes = np.argsort(-solute_sim, kind="stable")[: min(candidate_unique, len(solute_sim))]
        top_solvent = np.argsort(-solvent_sim, kind="stable")[: min(candidate_unique, len(solvent_sim))]

        exact_solvent_rows = rows_by_solvent.get(solvent, np.asarray([], dtype=np.int64))
        candidate_parts = [rows_by_solute[solute_values[index]] for index in top_solutes]
        candidate = np.unique(np.concatenate(candidate_parts)) if candidate_parts else np.asarray([], dtype=np.int64)
        if len(exact_solvent_rows):
            same_solvent = candidate[np.isin(candidate, exact_solvent_rows)]
            if len(same_solvent) >= min(k, 3):
                candidate = same_solvent
            else:
                candidate = np.unique(np.concatenate([candidate, exact_solvent_rows]))
        else:
            solvent_parts = [rows_by_solvent[solvent_values[index]] for index in top_solvent]
            candidate = np.unique(np.concatenate([candidate, *solvent_parts]))
        if len(candidate) == 0:
            continue

        candidate_solute_sim = solute_sim[train_solute_ids[candidate]]
        candidate_solvent_sim = solvent_sim[train_solvent_ids[candidate]]
        if np.isfinite(query_temperature[row_number]):
            temp_sim = np.exp(-np.abs(train_temperature[candidate] - query_temperature[row_number]) / temperature_scale_K)
            temp_sim[~np.isfinite(temp_sim)] = 0.0
        else:
            temp_sim = np.ones(len(candidate), dtype=float)
        score = solute_weight * candidate_solute_sim + solvent_weight * candidate_solvent_sim + temperature_weight * temp_sim
        selected = np.argsort(-score, kind="stable")[: min(k, len(score))]
        weights = np.maximum(score[selected], 1e-6) ** 4
        predictions[row_number] = float(np.average(y_train[candidate[selected]], weights=weights))
    return predictions


@dataclass(frozen=True)
class SimilarityResidualCalibrator:
    edges: tuple[float, ...]
    corrections: tuple[float, ...]
    counts: tuple[int, ...]
    global_correction: float
    clip: float

    def transform(self, similarity: np.ndarray) -> np.ndarray:
        values = np.asarray(similarity, dtype=float)
        indices = np.searchsorted(np.asarray(self.edges[1:-1]), values, side="right")
        result = np.full(len(values), self.global_correction, dtype=float)
        valid = np.isfinite(values)
        result[valid] = np.asarray(self.corrections, dtype=float)[indices[valid]]
        return result

    def to_dict(self) -> dict:
        return {
            "edges": list(self.edges),
            "corrections": list(self.corrections),
            "counts": list(self.counts),
            "global_correction": self.global_correction,
            "clip": self.clip,
        }


def fit_similarity_residual_calibrator(
    similarity: np.ndarray,
    residual: np.ndarray,
    *,
    edges: tuple[float, ...] = (0.0, 0.4, 0.6, 0.8, 0.9, 1.000001),
    min_count: int = 20,
    shrinkage: float = 20.0,
    clip: float = 0.5,
) -> SimilarityResidualCalibrator:
    similarity = np.asarray(similarity, dtype=float)
    residual = np.asarray(residual, dtype=float)
    valid = np.isfinite(similarity) & np.isfinite(residual)
    global_correction = float(np.median(residual[valid])) if np.any(valid) else 0.0
    corrections: list[float] = []
    counts: list[int] = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = valid & (similarity >= left) & (similarity < right)
        count = int(np.sum(mask))
        local = float(np.median(residual[mask])) if count >= min_count else global_correction
        weight = count / (count + shrinkage) if count else 0.0
        corrections.append(float(np.clip(weight * local + (1.0 - weight) * global_correction, -clip, clip)))
        counts.append(count)
    return SimilarityResidualCalibrator(tuple(edges), tuple(corrections), tuple(counts), global_correction, clip)


def fit_group_residual_correction(
    frame: pd.DataFrame,
    residual: np.ndarray,
    *,
    group_column: str = "solvent_id",
    min_count: int = 20,
    shrinkage: float = 20.0,
    clip: float = 0.5,
) -> dict[str, float]:
    """Fit solvent-specific median residuals using held-out calibration rows."""

    residual = np.asarray(residual, dtype=float)
    work = pd.DataFrame({"group": frame[group_column].astype(str).to_numpy(), "residual": residual})
    global_correction = float(np.median(residual[np.isfinite(residual)])) if np.isfinite(residual).any() else 0.0
    result = {"__global__": global_correction}
    for group, values in work.groupby("group", sort=True):
        values = values["residual"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < min_count:
            continue
        local = float(np.median(values))
        weight = len(values) / (len(values) + shrinkage)
        result[str(group)] = float(np.clip(weight * local + (1.0 - weight) * global_correction, -clip, clip))
    return result


def apply_group_residual_correction(frame: pd.DataFrame, correction: dict[str, float], *, group_column: str = "solvent_id") -> np.ndarray:
    global_correction = float(correction.get("__global__", 0.0))
    return np.asarray([correction.get(str(value), global_correction) for value in frame[group_column]], dtype=float)


def optimize_convex_weight(y_true: np.ndarray, first: np.ndarray, second: np.ndarray, *, steps: int = 101) -> dict:
    """Choose a convex blend on held-out predictions only."""

    y_true = np.asarray(y_true, dtype=float)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(first) & np.isfinite(second)
    weights = np.linspace(0.0, 1.0, steps)
    scores = [float(np.sqrt(np.mean((y_true[valid] - (weight * first[valid] + (1.0 - weight) * second[valid])) ** 2))) for weight in weights]
    best = int(np.argmin(scores))
    return {"weight_first": float(weights[best]), "weight_second": float(1.0 - weights[best]), "validation_RMSE": scores[best], "grid_steps": steps}


def top_k_regret(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, *, k: int = 3, min_candidates: int = 5) -> dict:
    """Regret after measuring the best true candidate among the predicted top-k."""

    work = frame[["canonical_solute_smiles", "Temperature_K"]].copy().reset_index(drop=True)
    work["true"] = np.asarray(y_true, dtype=float)
    work["pred"] = np.asarray(y_pred, dtype=float)
    regrets = []
    for _, group in work.groupby(["canonical_solute_smiles", "Temperature_K"], sort=False):
        if len(group) < min_candidates:
            continue
        order = np.argsort(-group["pred"].to_numpy(dtype=float), kind="stable")[:k]
        values = group["true"].to_numpy(dtype=float)
        regrets.append(float(np.max(values) - np.max(values[order])))
    return {
        f"top{k}_regret_n_groups": len(regrets),
        f"top{k}_mean_regret": float(np.mean(regrets)) if regrets else float("nan"),
        f"top{k}_median_regret": float(np.median(regrets)) if regrets else float("nan"),
        f"top{k}_P90_regret": float(np.quantile(regrets, 0.9)) if regrets else float("nan"),
    }
