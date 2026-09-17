"""Target definitions and source-equation validation."""

from __future__ import annotations

import numpy as np
import pandas as pd


R_GAS = 8.31446261815324  # J mol^-1 K^-1


def log10_mole_fraction(x: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Compute log10(x) without clipping; invalid non-positive values become NaN."""

    values = np.atleast_1d(np.asarray(x, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(values)
    out[~np.isfinite(out)] = np.nan
    if np.ndim(x) == 0:
        return float(out[0])
    return pd.Series(out, index=getattr(x, "index", None))


def log_s_lsolvent_from_mole_fraction(
    x: pd.Series | np.ndarray | float,
    density_g_cm3: pd.Series | np.ndarray | float,
    solvent_mw_g_mol: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    """Recalculate log10 mol/L of solute per litre of *pure solvent*.

    BigSolDB's convention is S = x/(1-x) * 1000*rho/M. This is not the
    concentration per litre of final solution and is intentionally named
    ``logS_Lsolvent`` throughout the project.
    """

    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    rho = np.asarray(density_g_cm3, dtype=float)
    mw = np.asarray(solvent_mw_g_mol, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = x_arr / (1.0 - x_arr) * 1000.0 * rho / mw
        out = np.log10(s)
    out[~np.isfinite(out)] = np.nan
    if np.ndim(x) == 0:
        return float(out[0])
    return pd.Series(out, index=getattr(x, "index", None))


def validate_main_targets(frame: pd.DataFrame, atol: float = 1e-8) -> dict[str, float | int | bool]:
    """Compare supplied v2.2 target columns against their stated identities."""

    result: dict[str, float | int | bool] = {}
    x = pd.to_numeric(frame["Solubility(mole_fraction)"], errors="coerce")
    official_logx = pd.to_numeric(frame["LogS(mole_fraction)"], errors="coerce")
    expected_logx = log10_mole_fraction(x)
    delta_logx = (expected_logx - official_logx).abs()
    valid_logx = delta_logx.notna()
    result["log_mole_fraction_rows_compared"] = int(valid_logx.sum())
    result["log_mole_fraction_max_abs_error"] = float(delta_logx[valid_logx].max()) if valid_logx.any() else float("nan")
    result["log_mole_fraction_matches"] = bool((delta_logx[valid_logx] <= atol).all()) if valid_logx.any() else False

    result["mole_fraction_nonpositive_rows"] = int((x <= 0).sum())
    result["mole_fraction_ge_one_rows"] = int((x >= 1).sum())

    if {"Solubility(mol/L)", "LogS(mol/L)"}.issubset(frame.columns):
        mol_l = pd.to_numeric(frame["Solubility(mol/L)"], errors="coerce")
        official_log_s_l = pd.to_numeric(frame["LogS(mol/L)"], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            expected_log_s_l = np.log10(mol_l)
        delta_log_s_l = (expected_log_s_l - official_log_s_l).abs()
        valid_log_s_l = delta_log_s_l.notna() & np.isfinite(delta_log_s_l)
        result["logS_Lsolvent_rows_compared"] = int(valid_log_s_l.sum())
        result["logS_Lsolvent_max_abs_error"] = float(delta_log_s_l[valid_log_s_l].max()) if valid_log_s_l.any() else float("nan")
        result["logS_Lsolvent_matches"] = bool((delta_log_s_l[valid_log_s_l] <= atol).all()) if valid_log_s_l.any() else False
    else:
        result["logS_Lsolvent_rows_compared"] = 0
        result["logS_Lsolvent_max_abs_error"] = float("nan")
        result["logS_Lsolvent_matches"] = None
    return result


def validate_gamma_identity(
    gamma_frame: pd.DataFrame, atol: float = 1e-8, rtol: float = 1e-5
) -> dict[str, float | int | bool]:
    """Verify the supplied ideal-solubility/activity-coefficient identities."""

    f = gamma_frame.copy()
    x = pd.to_numeric(f["Solubility(mole_fraction)"], errors="coerce")
    x_ideal = pd.to_numeric(f["Solubility_ideal(mole_fraction)"], errors="coerce")
    gamma = pd.to_numeric(f["gamma"], errors="coerce")
    ln_gamma = pd.to_numeric(f["ln_gamma"], errors="coerce")
    t = pd.to_numeric(f["Temperature_K"], errors="coerce")
    tm = pd.to_numeric(f["melting_point_K"], errors="coerce")
    hf = pd.to_numeric(f["fusion_enthalpy_kJ_mol"], errors="coerce") * 1000.0

    expected_ln_x_ideal = -(hf / R_GAS) * (1.0 / t - 1.0 / tm)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_x_ideal = np.exp(expected_ln_x_ideal)
        expected_gamma = expected_x_ideal / x
        expected_ln_gamma = np.log(expected_gamma)

    checks = {
        "ln_x_ideal": (np.log(x_ideal), expected_ln_x_ideal),
        "gamma": (gamma, expected_gamma),
        "ln_gamma": (ln_gamma, expected_ln_gamma),
    }
    summary: dict[str, float | int | bool] = {}
    for name, (observed, expected) in checks.items():
        delta = (observed - expected).abs()
        valid = delta.notna() & np.isfinite(delta)
        summary[f"{name}_rows_compared"] = int(valid.sum())
        summary[f"{name}_max_abs_error"] = float(delta[valid].max()) if valid.any() else float("nan")
        summary[f"{name}_max_relative_error"] = float(
            (delta[valid] / expected.abs()[valid].clip(lower=1e-300)).max()
        ) if valid.any() else float("nan")
        summary[f"{name}_matches"] = bool(
            np.isclose(observed[valid], expected[valid], atol=atol, rtol=rtol).all()
        ) if valid.any() else False
    return summary
