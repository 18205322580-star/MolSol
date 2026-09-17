#!/usr/bin/env python3
"""Tune and benchmark the V6 CatBoostRanker track.

The Ranker is a score-only model.  It never emits or is evaluated as a
predicted log-x/logS value.  Duplicate measurements are collapsed by median
only on this track; the regression track remains row-preserving.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import itertools
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import SPLITS_DIR, read_json, write_json
from src.data.splits import fold_indices, processed_hash, verify_manifest
from src.evaluation.provenance import make_provenance, write_provenance
from src.evaluation.ranking import ranker_metrics
from src.features.physchem import make_v6_feature_matrix
from src.features.rich import TrainOnlyFeatureFilter
from src.training.v6_common import (
    V6_FEATURE_SET,
    V6_SEED,
    collapse_rank_duplicates,
    cap_rank_groups,
    feature_schema_hash,
    load_feature_caches,
    load_model_frame,
    rank_candidate_frame,
    rank_group_keys,
    validate_rank_groups,
)


GRID = {
    "depth": (5, 6, 7),
    "learning_rate": (0.03, 0.06, 0.1),
    "iterations": (500, 1000, 1500),
}


def _rank_frame(frame: pd.DataFrame, min_candidates: int = 3) -> pd.DataFrame:
    collapsed = collapse_rank_duplicates(frame)
    selected, _ = rank_candidate_frame(collapsed, min_candidates=min_candidates)
    selected["_rank_group"] = rank_group_keys(selected).to_numpy()
    selected = selected.sort_values(
        ["_rank_group", "canonical_solvent_smiles", "sample_id"], kind="stable"
    ).reset_index(drop=True)
    validate_rank_groups(selected, selected["_rank_group"])
    return selected


def _rank_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    caches: dict,
    feature_set: str,
) -> tuple[np.ndarray, np.ndarray, TrainOnlyFeatureFilter, list[str], dict]:
    temperature = pd.to_numeric(train["Temperature_K"], errors="coerce").to_numpy(dtype=float)
    stats = {"mean": float(np.nanmean(temperature)), "std": float(np.nanstd(temperature))}
    common = {
        **caches,
        "feature_set": feature_set,
        "temperature_stats": stats,
        "physical_table": None,
        "physical_stage": "P0",
    }
    raw_train, names = make_v6_feature_matrix(train, **common)
    feature_filter = TrainOnlyFeatureFilter.fit(raw_train, names)
    x_train = feature_filter.transform(raw_train)
    del raw_train
    raw_validation, validation_names = make_v6_feature_matrix(validation, **common)
    if validation_names != names:
        raise AssertionError("Ranker feature names changed between train and validation")
    x_validation = feature_filter.transform(raw_validation)
    del raw_validation
    return x_train, x_validation, feature_filter, names, stats


def _rank_model(params: dict, *, seed: int = V6_SEED, n_jobs: int = 8) -> CatBoostRanker:
    return CatBoostRanker(
        depth=int(params["depth"]),
        learning_rate=float(params["learning_rate"]),
        iterations=int(params["iterations"]),
        loss_function="YetiRankPairwise",
        eval_metric="NDCG:top=5",
        random_seed=seed,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
        od_type="Iter",
        od_wait=100,
    )


def _fit_rank_model(
    params: dict,
    x_train: np.ndarray,
    train: pd.DataFrame,
    x_validation: np.ndarray,
    validation: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
    train_pool: Pool | None = None,
    validation_pool: Pool | None = None,
) -> CatBoostRanker:
    if train_pool is None:
        train_pool = Pool(x_train, train["log10_mole_fraction"].to_numpy(dtype=float), group_id=train["_rank_group"].astype(str).to_numpy())
    if validation_pool is None:
        validation_pool = Pool(
            x_validation,
            validation["log10_mole_fraction"].to_numpy(dtype=float),
            group_id=validation["_rank_group"].astype(str).to_numpy(),
        )
    model = _rank_model(params, seed=seed, n_jobs=n_jobs)
    model.fit(train_pool, eval_set=validation_pool, use_best_model=True, verbose=False)
    return model


def _grid_key(row: dict) -> tuple:
    def finite_or_bad(value: object, bad: float) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return bad
        return value if np.isfinite(value) else bad

    # The required selection order is top-3 regret, top-1, delta>=.5, then
    # Spearman.  Lower is better for regret; higher is better for the rest.
    return (
        finite_or_bad(row.get("rank_top3_mean_regret"), float("inf")),
        -finite_or_bad(row.get("rank_top1_accuracy"), -float("inf")),
        -finite_or_bad(row.get("rank_pairwise_delta05"), -float("inf")),
        -finite_or_bad(row.get("rank_spearman_ge5"), -float("inf")),
    )


def run_development(args: argparse.Namespace) -> int:
    frame = load_model_frame()
    manifest = read_json(args.manifest)
    verify_manifest(frame, manifest)
    if int(manifest["n_folds"]) != 1:
        raise ValueError("Ranker development tuning requires a one-fold manifest")
    indices = fold_indices(frame, manifest, 0, verify=False)
    train = _rank_frame(frame.iloc[indices["train"]].reset_index(drop=True), min_candidates=3)
    train_full_groups = int(train["_rank_group"].nunique())
    train = cap_rank_groups(train, max_groups=args.max_train_groups)
    validation = _rank_frame(frame.iloc[indices["val"]].reset_index(drop=True), min_candidates=3)
    caches = load_feature_caches(args.feature_set)
    x_train, x_validation, feature_filter, names, stats = _rank_features(train, validation, caches=caches, feature_set=args.feature_set)
    train_pool = Pool(x_train, train["log10_mole_fraction"].to_numpy(dtype=float), group_id=train["_rank_group"].astype(str).to_numpy())
    validation_pool = Pool(x_validation, validation["log10_mole_fraction"].to_numpy(dtype=float), group_id=validation["_rank_group"].astype(str).to_numpy())
    output = Path(args.output_dir) / "development" / (args.run_label or (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]))
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    configs = [
        {"depth": depth, "learning_rate": learning_rate, "iterations": iterations}
        for depth, learning_rate, iterations in itertools.product(GRID["depth"], GRID["learning_rate"], GRID["iterations"])
    ]
    effective_jobs = max(1, int(args.n_jobs) // max(1, int(args.n_parallel)))

    def evaluate_config(params: dict) -> dict:
        start = time.time()
        model = _fit_rank_model(params, x_train, train, x_validation, validation, seed=V6_SEED, n_jobs=effective_jobs, train_pool=train_pool, validation_pool=validation_pool)
        score = np.asarray(model.predict(x_validation), dtype=float)
        metrics = ranker_metrics(validation, validation["log10_mole_fraction"], score, min_candidates=3)
        row = {**params, "best_iteration": int(model.get_best_iteration()), "elapsed_seconds": time.time() - start, "catboost_thread_count": effective_jobs, **metrics}
        del model, score
        gc.collect()
        return row

    if args.n_parallel == 1:
        for params in configs:
            row = evaluate_config(params)
            rows.append(row)
            pd.DataFrame(rows).sort_values(list(GRID)).to_csv(output / "grid_partial.csv", index=False)
            print(json.dumps(row, indent=2))
    else:
        with ThreadPoolExecutor(max_workers=args.n_parallel) as executor:
            futures = [executor.submit(evaluate_config, params) for params in configs]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                pd.DataFrame(rows).sort_values(list(GRID)).to_csv(output / "grid_partial.csv", index=False)
                print(json.dumps(row, indent=2))
    grid = pd.DataFrame(rows).sort_values(list(GRID)).reset_index(drop=True)
    grid.to_csv(output / "grid.csv", index=False)
    selected = sorted(rows, key=_grid_key)[0]
    selected_params = {key: selected[key] for key in ("depth", "learning_rate", "iterations")}
    write_json(output / "selected_params.json", selected_params)
    write_json(
        output / "summary.json",
        {
            "status": "COMPLETE",
            "benchmark": manifest["benchmark"],
            "grid_size": len(rows),
            "grid": GRID,
            "selection_order": ["rank_top3_mean_regret", "rank_top1_accuracy", "rank_pairwise_delta05", "rank_spearman_ge5"],
            "selected": selected,
            "selected_params": selected_params,
            "n_train": len(train),
            "n_validation": len(validation),
            "n_train_groups": int(train["_rank_group"].nunique()),
            "n_train_groups_full_before_cap": train_full_groups,
            "max_train_groups": args.max_train_groups,
            "n_validation_groups": int(validation["_rank_group"].nunique()),
            "feature_schema_hash": feature_schema_hash(feature_filter),
            "feature_set": args.feature_set,
            "rank_loss": "YetiRankPairwise",
            "duplicate_policy": "Ranker only: median by solute/solvent/normalized temperature",
        },
    )
    write_json(output / "feature_filter.json", feature_filter.to_dict())
    write_json(output / "feature_names.json", feature_filter.kept_names)
    write_json(output / "config.json", {"manifest": str(args.manifest), "output": str(output), "n_jobs": args.n_jobs, "seed": V6_SEED})
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config={"benchmark": manifest["benchmark"], "model": "CatBoostRanker", "loss": "YetiRankPairwise", "grid": GRID, "feature_set": args.feature_set},
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=V6_SEED,
            model_parameters={"duplicate_policy": "ranker_only_median", "group_key": "canonical_solute_smiles + normalized Temperature_K"},
        ),
    )
    print(json.dumps({"output": str(output), "selected_params": selected_params}, indent=2))
    return 0


def _collapse_with_prediction(frame: pd.DataFrame, prediction: np.ndarray, prediction_name: str) -> pd.DataFrame:
    work = frame.reset_index(drop=True).copy()
    work["_prediction"] = np.asarray(prediction, dtype=float)
    work["_temperature_normalized"] = np.round(pd.to_numeric(work["Temperature_K"], errors="coerce"), 8)
    keys = ["canonical_solute_smiles", "canonical_solvent_smiles", "_temperature_normalized"]
    output = work.groupby(keys, sort=True, as_index=False, dropna=False).first()
    medians = work.groupby(keys, sort=True, dropna=False).agg(
        _true_median=("log10_mole_fraction", "median"), _prediction_median=("_prediction", "median")
    ).reset_index()
    output = output.drop(columns=["log10_mole_fraction", "_prediction"], errors="ignore").merge(medians, on=keys, how="left")
    output = output.rename(columns={"_true_median": "log10_mole_fraction", "_prediction_median": prediction_name})
    output["Temperature_K"] = output["_temperature_normalized"]
    return output.drop(columns=["_temperature_normalized"], errors="ignore").reset_index(drop=True)


def _unit_group_records(frame: pd.DataFrame, true: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    work = frame[["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"]].copy().reset_index(drop=True)
    work["true"] = np.asarray(true, dtype=float)
    work["score"] = np.asarray(score, dtype=float)
    rows: list[dict] = []
    for (solute, temperature), group in work.groupby(["canonical_solute_smiles", "Temperature_K"], sort=False):
        if len(group) < 3:
            continue
        yt = group["true"].to_numpy(dtype=float)
        ys = group["score"].to_numpy(dtype=float)
        order = np.argsort(-ys, kind="stable")
        records = {"solute": str(solute), "group_size": len(group)}
        records["top1"] = float(int(int(order[0]) == int(np.argmax(yt))))
        if len(group) >= 5:
            records["top3_regret"] = float(np.max(yt) - np.max(yt[order[:3]]))
            from scipy.stats import spearmanr

            records["spearman"] = float(spearmanr(yt, ys).statistic) if np.unique(yt).size > 1 and np.unique(ys).size > 1 else np.nan
            records["spearman_valid"] = float(np.isfinite(records["spearman"]))
        else:
            records["top3_regret"] = np.nan
            records["spearman"] = np.nan
            records["spearman_valid"] = 0.0
        pair_correct = 0
        pair_n = 0
        for left, right in itertools.combinations(range(len(group)), 2):
            delta = yt[left] - yt[right]
            if abs(delta) >= 0.5:
                pair_n += 1
                pair_correct += int(np.sign(delta) == np.sign(ys[left] - ys[right]))
        records["pair05_correct"] = pair_correct
        records["pair05_n"] = pair_n
        rows.append(records)
    return pd.DataFrame(rows)


def _bootstrap_rank_difference(frame: pd.DataFrame, true: np.ndarray, reg: np.ndarray, rank: np.ndarray, *, n_boot: int, seed: int) -> dict:
    a = _unit_group_records(frame, true, reg)
    b = _unit_group_records(frame, true, rank)
    if a.empty or b.empty:
        return {"n_units": 0, "n_boot": n_boot}
    a = a.rename(columns={column: f"reg_{column}" for column in a.columns if column != "solute"})
    b = b.rename(columns={column: f"rank_{column}" for column in b.columns if column != "solute"})
    a_by_unit = {unit: group.reset_index(drop=True) for unit, group in a.groupby("solute", sort=False)}
    b_by_unit = {unit: group.reset_index(drop=True) for unit, group in b.groupby("solute", sort=False)}
    units = np.asarray(sorted(set(a_by_unit) & set(b_by_unit)), dtype=object)
    if len(units) == 0:
        return {"n_units": 0, "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    differences = {key: [] for key in ("top3_regret", "top1", "pair05", "spearman")}

    def summarize(sample: pd.DataFrame, prefix: str) -> dict[str, float]:
        top3 = sample[f"{prefix}_top3_regret"].dropna().to_numpy(dtype=float)
        top1 = sample[f"{prefix}_top1"].to_numpy(dtype=float)
        pair_n = sample[f"{prefix}_pair05_n"].to_numpy(dtype=float)
        pair_c = sample[f"{prefix}_pair05_correct"].to_numpy(dtype=float)
        sp = sample.loc[sample[f"{prefix}_spearman_valid"] > 0, f"{prefix}_spearman"].to_numpy(dtype=float)
        return {
            "top3_regret": float(np.mean(top3)) if len(top3) else np.nan,
            "top1": float(np.mean(top1)) if len(top1) else np.nan,
            "pair05": float(np.sum(pair_c) / np.sum(pair_n)) if np.sum(pair_n) else np.nan,
            "spearman": float(np.mean(sp)) if len(sp) else np.nan,
        }

    point_reg = summarize(pd.concat([a_by_unit[unit] for unit in units], ignore_index=True), "reg")
    point_rank = summarize(pd.concat([b_by_unit[unit] for unit in units], ignore_index=True), "rank")
    for _ in range(n_boot):
        sampled_units = rng.choice(units, size=len(units), replace=True)
        sampled_reg = pd.concat([a_by_unit[unit] for unit in sampled_units], ignore_index=True)
        sampled_rank = pd.concat([b_by_unit[unit] for unit in sampled_units], ignore_index=True)
        reg = summarize(sampled_reg, "reg")
        ranker = summarize(sampled_rank, "rank")
        for key in differences:
            differences[key].append(ranker[key] - reg[key])
    result = {"n_units": int(len(units)), "n_boot": n_boot}
    for key, values in differences.items():
        values = np.asarray(values, dtype=float)
        valid = values[np.isfinite(values)]
        result[f"{key}_point_rank_minus_regression"] = float(point_rank[key] - point_reg[key])
        result[f"{key}_ci95_low"] = float(np.quantile(valid, 0.025)) if len(valid) else np.nan
        result[f"{key}_ci95_high"] = float(np.quantile(valid, 0.975)) if len(valid) else np.nan
    return result


def run_formal(args: argparse.Namespace) -> int:
    frame = load_model_frame()
    manifest = read_json(args.manifest)
    verify_manifest(frame, manifest)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    required = {"depth", "learning_rate", "iterations"}
    if not required <= set(params):
        raise ValueError(f"Ranker params missing: {sorted(required - set(params))}")
    regression_predictions = pd.read_csv(Path(args.regression_run) / "predictions.csv")
    regression_map = regression_predictions.set_index("sample_id")["predicted_target"]
    caches = load_feature_caches(args.feature_set)
    output = Path(args.output_dir) / "formal" / (args.run_label or (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]))
    output.mkdir(parents=True, exist_ok=False)
    all_comparison: list[pd.DataFrame] = []
    fold_metrics: list[dict] = []
    for fold in range(int(manifest["n_folds"])):
        indices = fold_indices(frame, manifest, fold, verify=False)
        train = _rank_frame(frame.iloc[indices["train"]].reset_index(drop=True), min_candidates=3)
        validation = _rank_frame(frame.iloc[indices["val"]].reset_index(drop=True), min_candidates=3)
        test_original = frame.iloc[indices["test"]].reset_index(drop=True)
        test = _rank_frame(test_original, min_candidates=3)
        x_train, x_validation, feature_filter, names, stats = _rank_features(train, validation, caches=caches, feature_set=args.feature_set)
        x_test_raw, _ = make_v6_feature_matrix(test, **{**caches, "feature_set": args.feature_set, "temperature_stats": stats, "physical_table": None, "physical_stage": "P0"})
        x_test = feature_filter.transform(x_test_raw)
        model = _fit_rank_model(params, x_train, train, x_validation, validation, seed=V6_SEED, n_jobs=args.n_jobs)
        rank_score = np.asarray(model.predict(x_test), dtype=float)
        rank_metrics = ranker_metrics(test, test["log10_mole_fraction"], rank_score, min_candidates=3)

        reg_original = test_original.copy()
        reg_original["_regression_prediction"] = reg_original["sample_id"].map(regression_map).to_numpy(dtype=float)
        reg_collapsed = _collapse_with_prediction(reg_original, reg_original["_regression_prediction"].to_numpy(), "regression_score")
        rank_eval = test.copy()
        rank_eval["ranker_score"] = rank_score
        comparison = rank_eval[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "log10_mole_fraction", "ranker_score"]].merge(
            reg_collapsed[["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "log10_mole_fraction", "regression_score"]],
            on=["canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K"],
            suffixes=("_ranker", "_regression"),
            how="inner",
            validate="one_to_one",
        )
        if len(comparison) != len(test):
            raise AssertionError("Regression and Ranker formal test candidates differ")
        comparison = comparison.rename(columns={"log10_mole_fraction_ranker": "true_target"})
        comparison["fold"] = fold
        all_comparison.append(comparison)
        fold_result = {
            "fold": fold,
            "ranker": rank_metrics,
            "regression_ranking": ranker_metrics(comparison, comparison["true_target"], comparison["regression_score"], min_candidates=3),
            "n_rank_train_rows": len(train),
            "n_rank_validation_rows": len(validation),
            "n_rank_test_rows": len(test),
            "n_rank_train_groups": int(train["_rank_group"].nunique()),
            "n_rank_validation_groups": int(validation["_rank_group"].nunique()),
            "n_rank_test_groups": int(test["_rank_group"].nunique()),
            "best_iteration": int(model.get_best_iteration()),
            "feature_schema_hash": feature_schema_hash(feature_filter),
        }
        fold_metrics.append(fold_result)
        fold_dir = output / f"fold_{fold}"
        fold_dir.mkdir()
        write_json(fold_dir / "metrics.json", fold_result)
        write_json(fold_dir / "feature_filter.json", feature_filter.to_dict())
        ranking_output = test[["sample_id", "canonical_solute_smiles", "canonical_solvent_smiles", "Temperature_K", "_rank_group"]].copy()
        ranking_output["true_target_median"] = test["log10_mole_fraction"].to_numpy(dtype=float)
        ranking_output["ranking_score"] = rank_score
        ranking_output["rank_within_solute_temperature"] = ranking_output.groupby("_rank_group", sort=False)["ranking_score"].rank(method="first", ascending=False).astype(int)
        # Intentionally no predicted_target/predicted_logS column in this file.
        ranking_output.to_csv(fold_dir / "ranking_predictions.csv", index=False)
        comparison.to_csv(fold_dir / "same_candidates_comparison.csv", index=False)
        del model, x_train, x_validation, x_test_raw, x_test, rank_score
        gc.collect()

    comparison = pd.concat(all_comparison, ignore_index=True)
    comparison.to_csv(output / "same_candidates_comparison.csv", index=False)
    global_ranker = ranker_metrics(comparison, comparison["true_target"], comparison["ranker_score"], min_candidates=3)
    global_regression = ranker_metrics(comparison, comparison["true_target"], comparison["regression_score"], min_candidates=3)
    bootstrap = _bootstrap_rank_difference(
        comparison.rename(columns={"canonical_solute_smiles": "canonical_solute_smiles", "ranker_score": "ranker_score", "regression_score": "regression_score"}),
        comparison["true_target"].to_numpy(dtype=float),
        comparison["regression_score"].to_numpy(dtype=float),
        comparison["ranker_score"].to_numpy(dtype=float),
        n_boot=args.n_boot,
        seed=V6_SEED,
    )
    ranker_pass = bool(
        np.isfinite(global_ranker.get("rank_top3_mean_regret", np.nan))
        and np.isfinite(global_regression.get("rank_top3_mean_regret", np.nan))
        and bootstrap.get("top3_regret_ci95_high", np.inf) < 0.0
        and global_ranker.get("rank_top1_accuracy", -np.inf) >= global_regression.get("rank_top1_accuracy", np.inf)
        and global_ranker.get("rank_pairwise_delta05", -np.inf) >= global_regression.get("rank_pairwise_delta05", np.inf)
    )
    summary = {
        "status": "COMPLETE",
        "benchmark": manifest["benchmark"],
        "manifest_hash": manifest["manifest_hash"],
            "model": "CatBoostRanker",
        "loss": "YetiRankPairwise",
        "model_params": params,
        "duplicate_policy": "Ranker only: median by solute/solvent/normalized temperature",
        "group_key": "canonical_solute_smiles + normalized Temperature_K",
        "global_ranker_metrics": global_ranker,
        "global_regression_ranking_metrics": global_regression,
        "fold_metrics": fold_metrics,
        "paired_bootstrap_rank_minus_regression": bootstrap,
        "ranker_pass": ranker_pass,
        "deploy_ranker": ranker_pass,
        "ranking_score_is_not_logS": True,
    }
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", {"manifest": str(args.manifest), "regression_run": str(args.regression_run), "params": str(args.params), "n_jobs": args.n_jobs, "seed": V6_SEED})
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config={"benchmark": manifest["benchmark"], "model": "CatBoostRanker", "loss": "YetiRankPairwise"},
            dataset_hash=processed_hash(frame),
            split_manifest_hash=manifest["manifest_hash"],
            seed=V6_SEED,
            model_parameters={"model_params": params, "group_key": "canonical_solute_smiles + normalized Temperature_K", "ranking_score_is_not_logS": True},
        ),
    )
    print(json.dumps({"output": str(output), "ranker_pass": ranker_pass, "global_ranker_metrics": global_ranker, "global_regression_ranking_metrics": global_regression}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["development", "formal"], required=True)
    parser.add_argument("--feature-set", choices=list("ABCDEF"), default="A")
    parser.add_argument("--manifest", type=Path, default=SPLITS_DIR / "development_cold_solute_fold0.json")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--regression-run", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "v6" / "ranker")
    parser.add_argument("--run-label")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--n-parallel", type=int, default=1)
    parser.add_argument("--max-train-groups", type=int, default=3000)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.mode == "development":
        return run_development(args)
    if args.params is None or args.regression_run is None:
        parser.error("formal mode requires --params and --regression-run")
    return run_formal(args)


if __name__ == "__main__":
    raise SystemExit(main())
