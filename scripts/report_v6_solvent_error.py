#!/usr/bin/env python3
"""Create solvent-level diagnostics from the V6 formal regression predictions."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "v6" / "production_solvent_error.csv")
    args = parser.parse_args()
    prediction = pd.read_csv(args.run_dir / "predictions.csv")
    coverage = pd.read_csv(ROOT / "reports" / "solvent_coverage.csv")
    current = coverage.loc[
        coverage["meets_default_coverage"].astype(str).str.lower().eq("true"), ["solvent", "SMILES"]
    ].drop_duplicates("SMILES")
    current = current.rename(columns={"solvent": "display_name", "SMILES": "solvent"})
    prediction["solute"] = prediction["solute"].astype(str)
    prediction["solvent"] = prediction["solvent"].astype(str)
    prediction["Temperature_K"] = np.round(pd.to_numeric(prediction["Temperature_K"], errors="coerce"), 8)
    prediction["true_target"] = pd.to_numeric(prediction["true_target"], errors="coerce")
    prediction["predicted_target"] = pd.to_numeric(prediction["predicted_target"], errors="coerce")
    accum = {
        solvent: {"n": 0, "sq": 0.0, "abs": 0.0, "bias": 0.0, "pair_n": 0, "pair_correct": 0, "screen_n": 0, "pred_top1": 0, "true_top1": 0, "pred_top3": 0}
        for solvent in current["solvent"]
    }
    for _, group in prediction.groupby(["solute", "Temperature_K"], sort=False):
        group = group.loc[np.isfinite(group["true_target"]) & np.isfinite(group["predicted_target"])].reset_index(drop=True)
        if len(group) < 2:
            continue
        for row in group.itertuples(index=False):
            item = accum.setdefault(row.solvent, {"n": 0, "sq": 0.0, "abs": 0.0, "bias": 0.0, "pair_n": 0, "pair_correct": 0, "screen_n": 0, "pred_top1": 0, "true_top1": 0, "pred_top3": 0})
            error = float(row.predicted_target - row.true_target)
            item["n"] += 1
            item["sq"] += error * error
            item["abs"] += abs(error)
            item["bias"] += error
        for left, right in itertools.combinations(range(len(group)), 2):
            a, b = group.iloc[left], group.iloc[right]
            delta = float(a.true_target - b.true_target)
            if abs(delta) < 0.5:
                continue
            for row, other in ((a, b), (b, a)):
                item = accum[row.solvent]
                item["pair_n"] += 1
                item["pair_correct"] += int(np.sign(float(row.true_target - other.true_target)) == np.sign(float(row.predicted_target - other.predicted_target)))
        if len(group) >= 5:
            true_order = np.argsort(-group["true_target"].to_numpy(dtype=float), kind="stable")
            pred_order = np.argsort(-group["predicted_target"].to_numpy(dtype=float), kind="stable")
            actual = str(group.iloc[int(true_order[0])]["solvent"])
            predicted = str(group.iloc[int(pred_order[0])]["solvent"])
            top3 = set(group.iloc[pred_order[:3]]["solvent"].astype(str))
            for solvent in group["solvent"].astype(str):
                item = accum[solvent]
                item["screen_n"] += 1
                item["pred_top1"] += int(solvent == predicted)
                item["true_top1"] += int(solvent == actual)
                item["pred_top3"] += int(solvent in top3)
    rows = []
    global_rmse = float(np.sqrt(np.mean((prediction["predicted_target"] - prediction["true_target"]) ** 2)))
    for _, solvent_row in current.iterrows():
        solvent = str(solvent_row["solvent"])
        item = accum[solvent]
        n = item["n"]
        pair_n = item["pair_n"]
        screen_n = item["screen_n"]
        rmse = float(np.sqrt(item["sq"] / n)) if n else np.nan
        mae = float(item["abs"] / n) if n else np.nan
        bias = float(item["bias"] / n) if n else np.nan
        pairwise = float(item["pair_correct"] / pair_n) if pair_n else np.nan
        warnings = []
        if n < 20:
            warnings.append("LOW_TEST_N")
        if np.isfinite(rmse) and rmse > global_rmse * 1.25:
            warnings.append("HIGH_RMSE")
        if np.isfinite(pairwise) and pairwise < 0.80:
            warnings.append("LOW_PAIRWISE_DELTA05")
        if np.isfinite(bias) and abs(bias) > 0.25:
            warnings.append("LARGE_ABS_BIAS")
        rows.append({
            "display_name": str(solvent_row["display_name"]),
            "canonical_solvent_smiles": solvent,
            "n": n,
            "RMSE": rmse,
            "MAE": mae,
            "bias_pred_minus_true": bias,
            "pair_count_delta05": pair_n,
            "pairwise_correct_delta05": item["pair_correct"],
            "pairwise_accuracy_delta05": pairwise,
            "screening_groups_ge5": screen_n,
            "predicted_top1_count": item["pred_top1"],
            "predicted_top1_frequency": item["pred_top1"] / screen_n if screen_n else np.nan,
            "true_top1_count": item["true_top1"],
            "true_top1_frequency": item["true_top1"] / screen_n if screen_n else np.nan,
            "predicted_top3_frequency": item["pred_top3"] / screen_n if screen_n else np.nan,
            "warnings": ";".join(warnings) if warnings else "OK",
        })
    result = pd.DataFrame(rows).sort_values(["warnings", "RMSE"], ascending=[True, False])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    write_json(args.output.with_suffix(".json"), {"source_run": str(args.run_dir), "global_rmse": global_rmse, "n_solvents": len(result), "warning_rows": int((result["warnings"] != "OK").sum())})
    print(f"wrote {args.output}; solvents={len(result)}; warnings={(result['warnings'] != 'OK').sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
