#!/usr/bin/env python3
"""Project a completed prediction run onto an audited row subset.

This is used for paired comparisons where the direct and thermodynamic tracks
must contain exactly the same sample IDs. It never retrains or changes a
prediction; it only filters rows and records the source run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import PROCESSED_DIR, read_json, write_json
from src.evaluation.provenance import make_provenance, write_provenance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="completed run directory containing predictions.csv")
    parser.add_argument(
        "--subset-column",
        default="strict_thermo_eligible",
        help="boolean column in the processed frame used as the row filter",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "projected")
    args = parser.parse_args()

    source_run = args.run.resolve()
    predictions = pd.read_csv(source_run / "predictions.csv")
    frame = pd.read_csv(PROCESSED_DIR / "bigsoldb_v2_2_processed.csv", low_memory=False)
    if args.subset_column not in frame.columns:
        raise KeyError(f"processed frame has no subset column: {args.subset_column}")
    allowed = set(frame.loc[frame[args.subset_column].astype(bool), "sample_id"].astype(str))
    predictions["sample_id"] = predictions["sample_id"].astype(str)
    projected = predictions.loc[predictions["sample_id"].isin(allowed)].copy()
    if projected.empty:
        raise ValueError("subset projection produced no rows")
    if projected["sample_id"].duplicated().any():
        raise ValueError("source prediction run contains duplicate sample IDs")

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    output = args.output_root / source_run.parent.parent.name / "strict_thermo_cold_solute" / run_id
    output.mkdir(parents=True, exist_ok=False)
    projected.to_csv(output / "predictions.csv", index=False)
    source_metrics = read_json(source_run / "metrics.json") if (source_run / "metrics.json").exists() else {}
    summary = {
        "source_run": str(source_run),
        "subset_column": args.subset_column,
        "n_source_rows": len(predictions),
        "n_subset_rows": len(projected),
        "source_metric_summary": source_metrics.get("metric_mean", {}),
    }
    write_json(output / "metrics.json", summary)
    write_json(
        output / "projection.json",
        {
            "source_run": str(source_run),
            "subset_column": args.subset_column,
            "subset_sample_id_sha256": hashlib.sha256(
                "\n".join(sorted(projected["sample_id"].astype(str))).encode("utf-8")
            ).hexdigest(),
        },
    )
    write_provenance(
        output / "provenance.json",
        make_provenance(
            ROOT,
            config={"source_run": str(source_run), "subset_column": args.subset_column},
            dataset_hash="processed:bigsoldb_v2_2_processed.csv",
            split_manifest_hash="projection-only; source split retained",
            seed=None,
            model_parameters={"operation": "row_projection", "source_run": str(source_run)},
        ),
    )
    print(json.dumps(summary, indent=2))
    print(f"saved projection: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
