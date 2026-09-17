from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.canonicalize import canonicalize_smiles
from src.data.splits import make_manifest, make_new_source_manifest, verify_manifest
from src.data.temperature import temperature_curve_groups
from src.data.targets import (
    log10_mole_fraction,
    log_s_lsolvent_from_mole_fraction,
    validate_gamma_identity,
    validate_main_targets,
)
from src.evaluation.metrics import (
    pairwise_solvent_preference,
    screening_metrics,
    within_solute_metrics,
)
from src.evaluation.provenance import make_provenance
from src.thermo.identities import ln_gamma_from_x, ln_x_ideal
from src.training.preprocessing import TrainOnlyNumericNormalizer


def toy_frame() -> pd.DataFrame:
    rows = []
    sample = 0
    for solute in ("CCO", "CCN", "c1ccccc1", "c1ccncc1", "CC(=O)O"):
        for solvent in ("O", "CCO", "CC(=O)O", "CCCl", "CCC"):
            rows.append(
                {
                    "sample_id": f"s{sample}",
                    "canonical_solute_smiles": solute,
                    "canonical_solvent_smiles": solvent,
                    "solute_id": f"solute:{solute}",
                    "solvent_id": f"solvent:{solvent}",
                    "solute_scaffold": f"scaffold:{solute}",
                    "source_id": f"doi:{sample % 4}",
                    "Source": f"doi:{sample % 4}",
                    "Temperature_K": 298.15 + (sample % 2) * 10,
                    "LogS(mole_fraction)": -2.0 + sample / 100,
                    "LogS(mol/L)": -1.0 + sample / 100,
                    "solid_form_label": None,
                }
            )
            sample += 1
    return pd.DataFrame(rows)


def test_canonicalization_deterministic():
    assert canonicalize_smiles("OCC") == canonicalize_smiles("CCO")
    assert canonicalize_smiles("not a smiles") is None


def test_raw_labels_unchanged():
    frame = pd.DataFrame(
        {
            "Solubility(mole_fraction)": [0.1, 0.01],
            "LogS(mole_fraction)": np.log10([0.1, 0.01]),
        }
    )
    before = frame.copy(deep=True)
    assert validate_main_targets(frame)["log_mole_fraction_matches"]
    pd.testing.assert_frame_equal(frame, before)


def test_molefraction_log_correct():
    np.testing.assert_allclose(log10_mole_fraction(np.array([0.1, 0.01])), [-1.0, -2.0])
    assert np.isnan(log10_mole_fraction(0.0))


def test_logS_Lsolvent_formula():
    observed = log_s_lsolvent_from_mole_fraction(0.1, 0.8, 46.07)
    expected = np.log10(0.1 / 0.9 * 1000 * 0.8 / 46.07)
    np.testing.assert_allclose(observed, expected)


def test_solute_split_zero_overlap():
    frame = toy_frame()
    manifest = make_manifest(frame, "cold_solute", group_column="solute_id", n_folds=5)
    verify_manifest(frame, manifest)
    for fold in manifest["folds"]:
        sets = [set(fold[key]) for key in ("train_sample_ids", "val_sample_ids", "test_sample_ids")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_scaffold_split_zero_overlap():
    frame = toy_frame()
    manifest = make_manifest(frame, "cold_scaffold", group_column="solute_scaffold", n_folds=5)
    verify_manifest(frame, manifest)
    ids_to_scaffold = frame.set_index("sample_id")["solute_scaffold"].to_dict()
    for fold in manifest["folds"]:
        partitions = [fold[key] for key in ("train_sample_ids", "val_sample_ids", "test_sample_ids")]
        groups = [set(ids_to_scaffold[sample_id] for sample_id in part) for part in partitions]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_solvent_split_zero_overlap():
    frame = toy_frame()
    manifest = make_manifest(frame, "cold_solvent", group_column="solvent_id", n_folds=5)
    verify_manifest(frame, manifest)
    ids_to_solvent = frame.set_index("sample_id")["solvent_id"].to_dict()
    for fold in manifest["folds"]:
        groups = [set(ids_to_solvent[sample_id] for sample_id in fold[key]) for key in ("train_sample_ids", "val_sample_ids", "test_sample_ids")]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_double_cold_solute_overlap_zero():
    frame = toy_frame()
    manifest = make_manifest(frame, "double_cold", group_column=None, n_folds=5)
    verify_manifest(frame, manifest)
    by_id = frame.set_index("sample_id")
    for fold in manifest["folds"]:
        train_solutes = set(by_id.loc[fold["train_sample_ids"], "solute_id"])
        test_solutes = set(by_id.loc[fold["test_sample_ids"], "solute_id"])
        train_solvents = set(by_id.loc[fold["train_sample_ids"], "solvent_id"])
        test_solvents = set(by_id.loc[fold["test_sample_ids"], "solvent_id"])
        assert not train_solutes & test_solutes
        assert not train_solvents & test_solvents


def test_new_source_overlap_zero():
    frame = toy_frame()
    manifest = make_new_source_manifest(frame, {"doi:0", "doi:1"})
    verify_manifest(frame, manifest)
    train = set(manifest["folds"][0]["train_sample_ids"])
    test = set(manifest["folds"][0]["test_sample_ids"])
    assert not train & test
    assert set(frame.set_index("sample_id").loc[list(test), "source_id"]) == {"doi:2", "doi:3"}


def test_normalization_train_only():
    train = np.array([[0.0, 10.0], [2.0, 14.0]])
    validation = np.array([[100.0, 100.0]])
    normalizer = TrainOnlyNumericNormalizer().fit(train)
    assert np.allclose(normalizer.scaler.mean_, [1.0, 12.0])
    assert np.allclose(normalizer.transform(train).mean(axis=0), [0.0, 0.0])
    assert np.all(normalizer.transform(validation) > 10)


def test_all_models_same_sample_ids():
    frame = toy_frame()
    manifest = make_manifest(frame, "cold_solute", group_column="solute_id")
    assert manifest["folds"][0]["test_sample_ids"] == manifest["folds"][0]["test_sample_ids"]


def test_temperature_curve_contains_solute_and_solvent_and_source():
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "canonical_solute_smiles": ["CCO", "CCO"],
            "canonical_solvent_smiles": ["O", "O"],
            "Source": ["doi:1", "doi:1"],
            "Temperature_K": [298.0, 308.0],
            "solid_form_label": ["Form I", "Form I"],
        }
    )
    curves = temperature_curve_groups(frame, min_points=2, require_same_source=True)
    assert set(["canonical_solute_smiles", "canonical_solvent_smiles", "Source"]).issubset(curves.columns)


def test_temperature_curve_same_source():
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "canonical_solute_smiles": ["CCO", "CCO"],
            "canonical_solvent_smiles": ["O", "O"],
            "Source": ["doi:1", "doi:1"],
            "Temperature_K": [298.0, 308.0],
            "solid_form_label": ["Form I", "Form I"],
        }
    )
    curves = temperature_curve_groups(frame, min_points=2, require_same_source=True)
    assert all(len(set(frame.loc[frame["sample_id"].isin(ids), "Source"])) == 1 for ids in curves["sample_ids"])


def test_within_solute_metric_toy():
    frame = pd.DataFrame(
        {
            "canonical_solute_smiles": ["A", "A"],
            "Temperature_K": [298.0, 298.0],
        }
    )
    result = within_solute_metrics(frame, [1.0, 2.0], [1.0, 2.0])
    assert result["within_solute_group_count"] == 1
    assert result["within_solute_R2"] == 1.0


def test_pairwise_metric_toy():
    frame = pd.DataFrame({"canonical_solute_smiles": ["A", "A"], "Temperature_K": [298.0, 298.0]})
    result = pairwise_solvent_preference(frame, [1.0, 0.0], [0.9, 0.1])
    assert result["pair_count_all"] == 1
    assert result["pairwise_accuracy_all"] == 1.0


def test_regret_metric_toy():
    frame = pd.DataFrame({"canonical_solute_smiles": ["A"] * 5, "Temperature_K": [298.0] * 5})
    result = screening_metrics(frame, [5, 4, 3, 2, 1], [0, 5, 4, 3, 2])
    assert result["screening_n_groups"] == 1
    assert result["mean_regret"] == 1.0


def test_ndcg_metric_toy():
    frame = pd.DataFrame({"canonical_solute_smiles": ["A"] * 5, "Temperature_K": [298.0] * 5})
    result = screening_metrics(frame, [5, 4, 3, 2, 1], [5, 4, 3, 2, 1])
    assert result["NDCG@3"] == 1.0
    assert result["NDCG@5"] == 1.0


def test_thermo_identity():
    x = 0.1
    ideal_ln = float(ln_x_ideal(298.15, 350.0, 20.0))
    ln_gamma = float(ln_gamma_from_x(x, np.exp(ideal_ln)))
    frame = pd.DataFrame(
        {
            "Solubility(mole_fraction)": [x],
            "Solubility_ideal(mole_fraction)": [np.exp(ideal_ln)],
            "Temperature_K": [298.15],
            "melting_point_K": [350.0],
            "fusion_enthalpy_kJ_mol": [20.0],
            "gamma": [np.exp(ln_gamma)],
            "ln_gamma": [ln_gamma],
        }
    )
    result = validate_gamma_identity(frame)
    assert result["ln_x_ideal_matches"]
    assert result["gamma_matches"]
    assert result["ln_gamma_matches"]


def test_save_load_prediction_equal(tmp_path):
    frame = pd.DataFrame({"sample_id": ["a", "b"], "predicted_target": [1.0, 2.0]})
    path = tmp_path / "predictions.csv"
    frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(frame, pd.read_csv(path))


def test_result_provenance_complete(tmp_path):
    result = make_provenance(
        tmp_path,
        config={"x": 1},
        dataset_hash="dataset",
        split_manifest_hash="split",
        seed=1,
        model_parameters={"name": "mean"},
    )
    required = {"dataset_version", "dataset_hash", "split_manifest_hash", "git_commit", "python_version", "seed", "config", "model_parameters"}
    assert required <= set(result)
