"""Metrics for a score-only solvent ranking track.

Ranker scores are deliberately kept separate from the regression target:
they are evaluated only through within-solute/temperature ordering metrics.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.evaluation.metrics import pairwise_solvent_preference, ranking_metrics, screening_metrics
from src.evaluation.similarity import top_k_regret


def ranker_metrics(
    frame: pd.DataFrame,
    y_true: Iterable[float],
    ranking_score: Iterable[float],
    *,
    min_candidates: int = 3,
) -> dict[str, float | int]:
    """Evaluate a ranking score without treating it as logS/log-x."""

    values = frame.reset_index(drop=True).copy()
    true = np.asarray(list(y_true), dtype=float)
    score = np.asarray(list(ranking_score), dtype=float)
    if len(values) != len(true) or len(values) != len(score):
        raise ValueError("ranking frame, target and score lengths differ")
    if "_rank_group" in values:
        groups = values["_rank_group"].astype(str)
    else:
        temperatures = np.round(pd.to_numeric(values["Temperature_K"], errors="coerce"), 8)
        groups = values["canonical_solute_smiles"].astype(str) + "|T=" + temperatures.map(lambda x: f"{x:.8f}")
    work = values[["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]].copy()
    work["_rank_group"] = groups.to_numpy()
    work["_true"] = true
    work["_score"] = score
    work = work.loc[np.isfinite(work["_true"]) & np.isfinite(work["_score"])].reset_index(drop=True)
    if min_candidates > 0:
        counts = work.groupby("_rank_group", sort=False)["canonical_solvent_smiles"].nunique()
        work = work.loc[work["_rank_group"].isin(counts[counts >= min_candidates].index)].reset_index(drop=True)
    if work.empty:
        return {
            "rank_n": 0,
            "rank_n_groups": 0,
            "rank_median_group_size": float("nan"),
            "rank_pairwise_delta03": float("nan"),
            "rank_pairwise_delta05": float("nan"),
            "rank_spearman_ge5": float("nan"),
            "rank_top1_accuracy": float("nan"),
            "rank_top3_mean_regret": float("nan"),
            "rank_top3_median_regret": float("nan"),
            "rank_top3_P90_regret": float("nan"),
            "rank_NDCG@3": float("nan"),
            "rank_NDCG@5": float("nan"),
        }
    metric_frame = work.rename(columns={"_true": "true", "_score": "pred"})
    # Existing metric helpers group by exact solute/temperature columns.  The
    # collapsed Ranker frame stores normalized temperatures, so this is the
    # same group contract without changing the observations.
    result = {}
    result.update(pairwise_solvent_preference(metric_frame, metric_frame["true"], metric_frame["pred"]))
    result.update(ranking_metrics(metric_frame, metric_frame["true"], metric_frame["pred"]))
    result.update(screening_metrics(metric_frame, metric_frame["true"], metric_frame["pred"], min_candidates=5))
    result.update(top_k_regret(metric_frame, metric_frame["true"].to_numpy(), metric_frame["pred"].to_numpy(), k=3, min_candidates=5))
    sizes = work.groupby("_rank_group", sort=False).size()
    return {
        "rank_n": int(len(work)),
        "rank_n_groups": int(len(sizes)),
        "rank_median_group_size": float(sizes.median()) if len(sizes) else float("nan"),
        "rank_pairwise_delta03": result.get("pairwise_accuracy_delta03", float("nan")),
        "rank_pairwise_delta05": result.get("pairwise_accuracy_delta05", float("nan")),
        "rank_spearman_ge5": result.get("candidate_ge5_Spearman", float("nan")),
        "rank_top1_accuracy": result.get("top1_accuracy", float("nan")),
        "rank_top3_mean_regret": result.get("top3_mean_regret", float("nan")),
        "rank_top3_median_regret": result.get("top3_median_regret", float("nan")),
        "rank_top3_P90_regret": result.get("top3_P90_regret", float("nan")),
        "rank_NDCG@3": result.get("NDCG@3", float("nan")),
        "rank_NDCG@5": result.get("NDCG@5", float("nan")),
    }
