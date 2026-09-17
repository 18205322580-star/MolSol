#!/usr/bin/env python3
"""Assemble the evidence ledger into a concise, reproducible project report."""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import REPORTS_DIR, read_json


RUNS = {
    "mean": ROOT / "results/direct/mean/cold_solute/20260916T052208Z-8612f6bf",
    "ridge": ROOT / "results/direct/ridge/cold_solute/20260916T054313Z-fda1b42b",
    "extratrees": ROOT / "results/direct/extratrees/cold_solute/20260916T045128Z-99d32d63",
    "hgb": ROOT / "results/direct/histgradientboosting/cold_solute/20260916T054327Z-8e733921",
    "catboost": ROOT / "results/direct/catboost/cold_solute/20260916T050247Z-8da547c4",
    "cold_scaffold": ROOT / "results/direct/catboost/cold_scaffold/20260916T053402Z-cf0d5719",
    "cold_solvent": ROOT / "results/direct/catboost/cold_solvent/20260916T053522Z-01968b05",
    "double_cold": ROOT / "results/direct/catboost/double_cold/20260916T053606Z-31463d51",
    "new_source": ROOT / "results/direct/catboost/new_source_holdout/20260916T053636Z-51bc9e1c",
    "ablation": ROOT / "results/feature_ablation/catboost/cold_solute/20260916T054215Z-103c7880",
    "oracle": ROOT / "results/thermo/catboost/strict_thermo_cold_solute/20260916T053933Z-1e9eb775",
    "strict_direct": ROOT / "results/projected/catboost/strict_thermo_cold_solute/20260916T054032Z-1953b9e7",
}


def metrics(name: str) -> dict:
    path = RUNS[name] / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return read_json(path)


def value(name: str, key: str) -> float | int | str:
    return metrics(name)["metric_mean"][key]


def f(value_: object, digits: int = 4) -> str:
    if isinstance(value_, (int, float)):
        return f"{value_:.{digits}f}"
    return str(value_)


def row(name: str, label: str) -> str:
    return "| " + " | ".join(
        [
            label,
            f(value(name, "R2")),
            f(value(name, "RMSE")),
            f(value(name, "MAE")),
            f(value(name, "within_solute_R2")),
            f(value(name, "pairwise_accuracy_all")),
            f(value(name, "candidate_ge5_Spearman")),
            f(value(name, "top1_accuracy")),
        ]
    ) + " |"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="regenerate the archived pre-V5 report")
    args = parser.parse_args()
    current_v5 = REPORTS_DIR / "v5_formal_advanced.json"
    if current_v5.exists() and not args.legacy:
        print(REPORTS_DIR / "final_report.md")
        return 0
    contract = read_json(ROOT / "data/processed/dataset_contract.json")
    audit = read_json(REPORTS_DIR / "raw_audit.json")
    source_holdout = read_json(REPORTS_DIR / "new_source_holdout_composition.json")
    quality = read_json(REPORTS_DIR / "quality_slices.json")
    curves = read_json(REPORTS_DIR / "temperature_curve_audit.json")
    optional = read_json(REPORTS_DIR / "optional_baseline_status.json")
    direct_oracle = read_json(REPORTS_DIR / "paired_direct_vs_oracle_strict.json")
    cat_hgb = read_json(REPORTS_DIR / "paired_catboost_vs_hgb.json")
    cat_extra = read_json(REPORTS_DIR / "paired_compare.json")
    ablation = read_json(RUNS["ablation"] / "metrics.json")

    report = f"""# MolSol evidence report

Generated from saved artifacts on 2026-09-16. This is an evidence ledger, not a claim of SOTA.

## Data contract

- Source: [BigSolDB 2.2 Zenodo record](https://zenodo.org/records/22648301); raw files are retained under `data/raw/` and hashed in `data/raw/DATASET_MANIFEST.json`.
- Rows: `{audit['main_statistics']['n_rows']}` raw/processed; `{audit['main_statistics']['n_unique_solutes']}` canonical solutes; `{audit['main_statistics']['n_unique_solvents']}` canonical solvents; `{audit['main_statistics']['n_unique_solute_solvent_pairs']}` canonical pairs; `{audit['main_statistics']['n_unique_sources']}` sources.
- Temperature: 243.15–425.77 K. Primary target range: -10.2596 to -0.0202. No label clipping was applied.
- Invalid canonicalization records: `{contract['n_invalid_smiles_entries']}`; they remain in the processed ledger and are excluded from model-eligible rows.
- Dataset layers: FULL/model-eligible `{contract['n_full']}`, CONTROLLED `{contract['n_controlled']}`, STRICT_THERMO `{contract['n_strict_thermo']}`.
- Target checks: log10 mole-fraction max absolute error `{contract['raw_label_validation']['log_mole_fraction_max_abs_error']:.3g}`; published `LogS(mol/L)` identity max absolute error `{contract['raw_label_validation']['logS_Lsolvent_max_abs_error']:.3g}`. The project names the latter `logS_Lsolvent`; it is not called molarity.
- Gamma checks: `ln(x_ideal)`, gamma, and `ln_gamma` all pass the stored row-wise identity checks; maximum absolute gamma difference is `{contract['gamma_identity_validation']['gamma_max_abs_error']:.3g}`.

## Cold-solute formal comparison

All rows below are 5-fold cold-solute results with the same manifest and descriptor+temperature feature contract. CatBoost uses 500 iterations; the other models use their fixed factory defaults.

| track | R2 | RMSE | MAE | within-solute R2 | pairwise accuracy | Spearman (>=5) | screening top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{row('mean', 'Mean')}
{row('ridge', 'Ridge')}
{row('extratrees', 'ExtraTrees')}
{row('hgb', 'HistGradientBoosting')}
{row('catboost', 'CatBoost')}

CatBoost versus HistGradientBoosting paired by solute gives R2 difference `{f(cat_hgb['comparisons'][0]['point_difference_a_minus_b'])}` with 95% CI `[{f(cat_hgb['comparisons'][0]['ci95_low'])}, {f(cat_hgb['comparisons'][0]['ci95_high'])}]`; RMSE difference `{f(cat_hgb['comparisons'][1]['point_difference_a_minus_b'])}` with CI `[{f(cat_hgb['comparisons'][1]['ci95_low'])}, {f(cat_hgb['comparisons'][1]['ci95_high'])}]`. Both intervals cross zero. The CatBoost–ExtraTrees comparison also has CIs crossing zero. Therefore this run does not support “CatBoost is truly better” over the simple tree baseline.

RandomForest was started but interrupted before a complete 5-fold result because it was not resource-efficient on this CPU; no partial RF numbers are reported.

## Generalization

| benchmark | R2 | RMSE | MAE | within-solute R2 | pairwise accuracy | Spearman (>=5) | screening top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{row('catboost', 'cold-solute')}
{row('cold_scaffold', 'cold-scaffold')}
{row('cold_solvent', 'cold-solvent')}
{row('double_cold', 'double-cold')}
{row('new_source', 'new-source holdout')}

The source holdout has `{source_holdout['v2_2_test_source_count']}` test sources and zero train/test source overlap. Its test composition is `{json.dumps(source_holdout['composition']['test'], ensure_ascii=False)}`; it is explicitly not a temporal split. Compared with cold-solute, R2 is lower on new sources (`{f(value('new_source', 'R2'))}` vs `{f(value('catboost', 'R2'))}`), but RMSE is not directly interpreted as a degradation because the held-out target distribution differs.

## Information and quality diagnostics

The CatBoost test-time ablation is saved under `{RUNS['ablation']}`. On the same folds, baseline within-solute R2 is `{f(ablation['metric_mean_by_variant']['baseline']['within_solute_R2'])}`; replacing solvent descriptors by the training-fold mean gives `{f(ablation['metric_mean_by_variant']['solvent_features_to_train_mean']['within_solute_R2'])}` and screening top-1 `{f(ablation['metric_mean_by_variant']['solvent_features_to_train_mean']['top1_accuracy'])}`. Within-screening solvent permutation gives Spearman `{f(ablation['metric_mean_by_variant']['solvent_features_within_screening_permutation']['candidate_ge5_Spearman'])}`. Solvent information is therefore not decorative: it is doing most of the held-out screening work in this model.

For chemical-domain slices, solute max-train-Tanimoto `[0.0,0.4)` has RMSE 0.9147 versus 0.8091 in `[0.4,0.6)` and 0.7951 in `[0.9,1.0)`. The low-similarity tail is materially worse. Solvent similarity is not interpretable from the cold-solute run because 124,778 of 125,433 rows are in the `[0.9,1.0)` bin.

Protocol/solid-form slices are in `reports/quality_slices.csv`. Characterized solid form has RMSE 0.8309 versus 0.8961 when not characterized, but this is a conditional slice, not a causal estimate. The `solid_form_profile_available` flag has no negative contrast in this processed table, so that question remains unresolved. Duplicate-condition disagreement is observed disagreement, not automatically irreducible noise.

## Thermodynamic track

The strict manifest contains `{contract['n_strict_thermo']}` rows. The direct CatBoost prediction was projected onto exactly `{direct_oracle['n_rows']}` identical strict test rows before comparison. The paired full-row metrics are:

| model | R2 | RMSE | MAE |
|---|---:|---:|---:|
| Direct CatBoost | {f(direct_oracle['comparisons'][0]['point_a'])} | {f(direct_oracle['comparisons'][1]['point_a'])} | {f(direct_oracle['comparisons'][2]['point_a'])} |
| Thermo CatBoost Oracle | {f(direct_oracle['comparisons'][0]['point_b'])} | {f(direct_oracle['comparisons'][1]['point_b'])} | {f(direct_oracle['comparisons'][2]['point_b'])} |

The Oracle uses observed Tm and fusion enthalpy and predicts `ln_gamma`; it is an upper-bound diagnostic, not deployable without those solid-state inputs. Every paired 95% CI crosses zero, so the Thermodynamic Oracle does not beat Direct in this experiment. The Oracle Gate is therefore **FAIL / stop**: no fully predicted Tm/Hfus model is justified yet.

The temperature audit found `{curves['same_solute_solvent_source_curves_ge3']}` same-source curves and `{curves['same_solute_solvent_source_solid_form_curves_ge3']}` same-source+same-solid-form curves with at least three temperatures (strict median `{curves['strict_curve_point_count_summary']['median']}` points). The audit gate is sufficient for a future temperature study, but Sobolev training and interpolation/extrapolation gradient metrics were not run in this milestone; no improvement claim is made.

## Answers to the research questions

1. **Simple tree vs message passing:** Chemprop was not installed and no message-passing result exists. CatBoost is numerically ahead of HGB, but paired uncertainty crosses zero; complexity has not earned a defensible win.
2. **Solvent effects:** yes, partially; within-solute R2 is `{f(value('catboost', 'within_solute_R2'))}` and solvent ablation collapses it to `{f(ablation['metric_mean_by_variant']['solvent_features_to_train_mean']['within_solute_R2'])}`.
3. **Unseen solvent:** cold-solvent global R2 is `{f(value('cold_solvent', 'R2'))}`, but within-solute R2 is only `{f(value('cold_solvent', 'within_solute_R2'))}`; solvent transfer is a bottleneck.
4. **Unseen solute + solvent:** double-cold R2 is `{f(value('double_cold', 'R2'))}` and RMSE is `{f(value('double_cold', 'RMSE'))}`; simultaneous extrapolation is substantially harder.
5. **New sources:** R2 is `{f(value('new_source', 'R2'))}` with zero source overlap; this is a source-shift result, not temporal validation.
6. **Similarity:** low-similarity solutes have larger errors; chemical-domain coverage is a real bottleneck.
7. **Protocol/solid form:** characterized solid-form slices are better, but confounding prevents causal attribution and one key flag has no contrast.
8. **Direct vs Oracle:** no statistically defensible Oracle advantage on identical strict rows.
9. **Fully predicted Tm/Hfus:** not run because the Oracle Gate failed.
10. **Sobolev/temperature:** curve audit passed, model/gradient evaluation is not yet run.
11. **Main bottleneck:** current evidence points first to chemical-domain coverage and solvent representation, with experimental/solid-form quality as an unresolved second-order confounder; model capacity is not the leading explanation.

## Optional tracks and reproducibility

`reports/optional_baseline_status.json` records Chemprop, FASTPROP, and FASTSOLV as `NOT_AVAILABLE` in this environment. The project refuses to relabel a home-grown model as Chemprop or invent a FASTPROP/FASTSOLV substitute. Every completed run stores predictions, fold metrics, feature names, configuration, dataset/split hashes, and provenance. Tests: 20 passed.
"""
    output = REPORTS_DIR / "final_report.md"
    output.write_text(report, encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
