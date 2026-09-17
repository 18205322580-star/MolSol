"""Thermodynamic oracle composition and ln(gamma) feature target helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .identities import ln_x_from_decomposition, ln_x_ideal, log10_mole_fraction_from_ln


def add_oracle_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ln_x_ideal_oracle"] = ln_x_ideal(
        out["Temperature_K"], out["melting_point_K"], out["fusion_enthalpy_kJ_mol"]
    )
    out["ln_x_oracle_from_observed_gamma"] = ln_x_from_decomposition(
        out["ln_x_ideal_oracle"], out["ln_gamma"]
    )
    out["log10_mole_fraction_oracle"] = log10_mole_fraction_from_ln(
        out["ln_x_oracle_from_observed_gamma"]
    )
    return out


def finite_thermo_mask(frame: pd.DataFrame) -> pd.Series:
    columns = ["Temperature_K", "melting_point_K", "fusion_enthalpy_kJ_mol", "ln_gamma"]
    return frame[columns].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)

