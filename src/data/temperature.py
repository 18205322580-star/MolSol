"""Temperature-curve audit that preserves source and solid-form boundaries."""

from __future__ import annotations

import pandas as pd


def temperature_curve_groups(
    frame: pd.DataFrame,
    *,
    min_points: int = 3,
    require_same_source: bool = True,
    require_same_solid_form: bool = False,
) -> pd.DataFrame:
    keys = ["canonical_solute_smiles", "canonical_solvent_smiles"]
    if require_same_source:
        keys.append("Source")
    if require_same_solid_form:
        keys.append("solid_form_label")
    grouped = frame.groupby(keys, dropna=False, sort=False)
    rows = []
    for key, group in grouped:
        if len(group) < min_points or group["Temperature_K"].nunique() < min_points:
            continue
        if require_same_solid_form and group["solid_form_label"].isna().any():
            continue
        record = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        record.update(
            {
                "n_points": int(len(group)),
                "n_temperatures": int(group["Temperature_K"].nunique()),
                "temperature_min_K": float(group["Temperature_K"].min()),
                "temperature_max_K": float(group["Temperature_K"].max()),
                "sample_ids": group["sample_id"].astype(str).tolist(),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def temperature_curve_audit(frame: pd.DataFrame) -> dict:
    base = temperature_curve_groups(frame, min_points=3, require_same_source=True, require_same_solid_form=False)
    strict = temperature_curve_groups(frame, min_points=3, require_same_source=True, require_same_solid_form=True)
    return {
        "same_solute_solvent_source_curves_ge3": int(len(base)),
        "same_solute_solvent_source_solid_form_curves_ge3": int(len(strict)),
        "base_curve_point_count_summary": {
            "n": int(len(base)),
            "median": float(base["n_points"].median()) if not base.empty else None,
            "max": int(base["n_points"].max()) if not base.empty else None,
        },
        "strict_curve_point_count_summary": {
            "n": int(len(strict)),
            "median": float(strict["n_points"].median()) if not strict.empty else None,
            "max": int(strict["n_points"].max()) if not strict.empty else None,
        },
        "sobolev_status": "SUFFICIENT_CLEAN_CURVES" if len(strict) >= 20 else "INSUFFICIENT CLEAN CURVES",
    }

