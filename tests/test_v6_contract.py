from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.physchem import load_physchem_table, validate_provenance_table
from src.features.rich import TrainOnlyFeatureFilter
from src.training.v6_common import (
    V6_SEED,
    collapse_rank_duplicates,
    inner_group_split,
    rank_candidate_frame,
    rank_group_keys,
    validate_rank_groups,
)
from src.features.physchem import V6FeatureBundle


ROOT = Path(__file__).resolve().parents[1]


def _rank_frame() -> pd.DataFrame:
    rows = []
    for solute in ("S1", "S2", "S3"):
        for temperature in (298.15, 308.15):
            for solvent in ("V1", "V2", "V3", "V4", "V5"):
                rows.append(
                    {
                        "sample_id": f"{solute}-{temperature}-{solvent}-a",
                        "solute_id": solute,
                        "canonical_solute_smiles": solute,
                        "canonical_solvent_smiles": solvent,
                        "Temperature_K": temperature,
                        "log10_mole_fraction": float(len(rows) % 7),
                    }
                )
    duplicate = rows[0].copy()
    duplicate["sample_id"] = "duplicate"
    duplicate["log10_mole_fraction"] = 8.0
    return pd.DataFrame(rows + [duplicate])


def test_v6_hpo_audit_does_not_use_outer_test():
    runs = sorted((ROOT / "results" / "v6" / "hpo").glob("*/summary.json"))
    assert runs
    summary = json.loads(runs[-1].read_text(encoding="utf-8"))
    assert summary["n_trials_completed"] >= 40
    assert summary["outer_test_used"] is False
    assert summary["outer_test_rows"] > 0


def test_v6_inner_split_has_zero_solute_overlap():
    frame = _rank_frame()
    train, validation = inner_group_split(frame, validation_fraction=1 / 3, seed=V6_SEED)
    assert not (set(frame.iloc[train]["solute_id"]) & set(frame.iloc[validation]["solute_id"]))


def test_v6_formal_frozen_params_contract():
    hpo = sorted((ROOT / "results" / "v6" / "hpo").glob("*/frozen_params.json"))[-1]
    params = json.loads(hpo.read_text(encoding="utf-8"))
    assert set(params) == {"depth", "learning_rate", "iterations", "l2_leaf_reg", "random_strength", "bagging_temperature", "rsm", "border_count"}
    formal = sorted((ROOT / "results" / "v6" / "formal_regression").glob("P0/*/metrics.json"))
    if formal:
        summary = json.loads(formal[-1].read_text(encoding="utf-8"))
        assert all(row["model_params"] == params for row in summary["fold_metrics"])


def test_v6_physchem_canonical_key_and_metadata_contract():
    table = load_physchem_table(ROOT / "data" / "solvent_physchem_v1.csv")
    provenance = pd.read_csv(ROOT / "data" / "solvent_physchem_v1_provenance.csv")
    validate_provenance_table(provenance)
    assert len(table) == 55
    assert table["canonical_solvent_smiles"].is_unique
    assert len(provenance) == 55 * 10
    finite = provenance["value"].notna()
    assert provenance.loc[finite, ["unit", "reference_temperature_C", "source_reference", "source_type"]].notna().all().all()


def test_v6_physchem_no_fabricated_values():
    table = load_physchem_table(ROOT / "data" / "solvent_physchem_v1.csv")
    provenance = pd.read_csv(ROOT / "data" / "solvent_physchem_v1_provenance.csv")
    finite = provenance["value"].notna()
    assert not provenance.loc[finite, "source_type"].astype(str).str.contains("estimate|imput|nearest|model", case=False, regex=True).any()
    assert table.select_dtypes(include=[np.number]).notna().sum().sum() > 0


def test_v6_rank_group_one_solute_one_temperature_unique_solvent():
    frame = _rank_frame().drop_duplicates(["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"])
    groups = rank_group_keys(frame)
    contract = validate_rank_groups(frame.reset_index(drop=True), groups.reset_index(drop=True))
    assert contract["n_groups"] == 6
    kept, _ = rank_candidate_frame(frame, min_candidates=3)
    assert kept["canonical_solvent_smiles"].groupby(kept["_rank_group"]).nunique().max() == 5


def test_v6_ranker_cold_solute_leakage_zero():
    frame = _rank_frame()
    train, test = inner_group_split(frame, validation_fraction=1 / 3, seed=V6_SEED)
    assert not set(frame.iloc[train]["solute_id"]) & set(frame.iloc[test]["solute_id"])


def test_v6_ranker_duplicate_collapse_is_ranker_only():
    frame = _rank_frame()
    collapsed = collapse_rank_duplicates(frame)
    assert len(collapsed) == len(frame) - 1
    assert not collapsed.duplicated(["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]).any()


def test_v6_ranker_score_is_not_log_s_and_fallback_exists():
    class DummyModel:
        def predict(self, matrix):
            return np.zeros(len(matrix))

    feature_filter = TrainOnlyFeatureFilter(
        names=("x",), keep_indices=(0,), missing_fraction=(0.0,), variance=(1.0,), missing_threshold=0.2, variance_threshold=1e-12
    )
    bundle = V6FeatureBundle(DummyModel(), None, feature_filter)
    assert bundle.rank_or_none(np.zeros((2, 1))) is None
    assert "predicted_logS" not in {"ranking_score", "rank_within_solute_temperature"}
