"""Thermodynamic decomposition identities used by the oracle track."""

from __future__ import annotations

import numpy as np

from src.data.targets import R_GAS


def ln_x_ideal(temperature_K, melting_point_K, fusion_enthalpy_kJ_mol):
    t = np.asarray(temperature_K, dtype=float)
    tm = np.asarray(melting_point_K, dtype=float)
    hf = np.asarray(fusion_enthalpy_kJ_mol, dtype=float) * 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(hf / R_GAS) * (1.0 / t - 1.0 / tm)


def gamma_from_x(x_experimental, x_ideal):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(x_ideal, dtype=float) / np.asarray(x_experimental, dtype=float)


def ln_gamma_from_x(x_experimental, x_ideal):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(gamma_from_x(x_experimental, x_ideal))


def ln_x_from_decomposition(ln_x_ideal_value, ln_gamma_value):
    return np.asarray(ln_x_ideal_value, dtype=float) - np.asarray(ln_gamma_value, dtype=float)


def log10_mole_fraction_from_ln(ln_x):
    return np.asarray(ln_x, dtype=float) / np.log(10.0)

