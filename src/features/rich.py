"""Cached rich 2-D molecular features for the V5 known-solvent track."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys

from src.features.molecules import DESCRIPTOR_NAMES, MoleculeFeatureCache, pair_feature_names


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _safe_float(value: object) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return converted if np.isfinite(converted) else float("nan")


@dataclass
class NumericMoleculeCache:
    """A numeric feature matrix keyed by canonical SMILES, never row position."""

    smiles: list[str]
    values: np.ndarray
    names: list[str]
    metadata: dict

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float32)
        self._index = {smile: index for index, smile in enumerate(self.smiles)}
        if self.values.shape != (len(self.smiles), len(self.names)):
            raise ValueError("cache shape does not match smiles/names")

    @classmethod
    def build(
        cls,
        smiles: Iterable[str],
        path: str | Path,
        *,
        names: list[str],
        vector_fn: Callable[[str], np.ndarray],
        metadata: dict,
    ) -> "NumericMoleculeCache":
        unique = sorted({str(value) for value in smiles if value is not None and str(value) != "nan"})
        values = np.vstack([vector_fn(smile) for smile in unique]).astype(np.float32)
        cache = cls(unique, values, names, metadata)
        cache.save(path)
        return cache

    @classmethod
    def load(cls, path: str | Path) -> "NumericMoleculeCache":
        path = Path(path)
        arrays = np.load(path.with_suffix(".npz"))
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(list(metadata["smiles"]), arrays["values"], list(metadata["names"]), metadata)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), values=self.values)
        payload = {**self.metadata, "smiles": self.smiles, "names": self.names}
        path.with_suffix(".json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def indices_for(self, smiles: Iterable[str]) -> np.ndarray:
        try:
            return np.fromiter((self._index[str(value)] for value in smiles), dtype=np.int64)
        except KeyError as exc:
            raise KeyError(f"SMILES missing from feature cache: {exc.args[0]}") from exc

    def matrix_for(
        self,
        smiles: Iterable[str],
        *,
        vector_fn: Callable[[str], np.ndarray] | None = None,
        allow_compute_missing: bool = False,
    ) -> np.ndarray:
        """Return rows in input order; novel molecules can be computed without mutating the cache."""

        values = []
        for value in smiles:
            key = str(value)
            index = self._index.get(key)
            if index is not None:
                values.append(self.values[index])
            elif allow_compute_missing and vector_fn is not None:
                values.append(vector_fn(key))
            else:
                raise KeyError(f"SMILES missing from feature cache: {key}")
        return np.asarray(values, dtype=np.float32)


def rdkit_full_names() -> list[str]:
    return [name for name, _ in Descriptors.descList]


def rdkit_full_vector(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid canonical SMILES: {smiles}")
    values = []
    for _, function in Descriptors.descList:
        try:
            values.append(_safe_float(function(molecule)))
        except Exception:  # descriptor implementations are third-party code
            values.append(float("nan"))
    return np.asarray(values, dtype=np.float32)


def maccs_names() -> list[str]:
    return [f"MACCS_{index}" for index in range(167)]


def maccs_vector(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid canonical SMILES: {smiles}")
    bit_vector = MACCSkeys.GenMACCSKeys(molecule)
    return np.asarray([bit_vector.GetBit(index) for index in range(167)], dtype=np.float32)


def mordred_names() -> list[str]:
    calculator = _mordred_calculator()
    return [str(descriptor) for descriptor in calculator.descriptors]


@lru_cache(maxsize=1)
def _mordred_calculator():
    try:
        from mordred import Calculator, descriptors
    except ImportError as exc:
        raise RuntimeError("Mordred is not installed; install molsol[mordred]") from exc
    return Calculator(descriptors, ignore_3D=True)


def mordred_vector(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid canonical SMILES: {smiles}")
    return np.asarray([_safe_float(value) for value in _mordred_calculator()(molecule)], dtype=np.float32)


def build_rdkit_full_cache(smiles: Iterable[str], path: str | Path) -> NumericMoleculeCache:
    return NumericMoleculeCache.build(
        smiles,
        path,
        names=rdkit_full_names(),
        vector_fn=rdkit_full_vector,
        metadata={"kind": "rdkit_full_2d", "rdkit_version": _package_version("rdkit")},
    )


def build_maccs_cache(smiles: Iterable[str], path: str | Path) -> NumericMoleculeCache:
    return NumericMoleculeCache.build(
        smiles,
        path,
        names=maccs_names(),
        vector_fn=maccs_vector,
        metadata={"kind": "maccs_keys", "rdkit_version": _package_version("rdkit")},
    )


def build_mordred_cache(smiles: Iterable[str], path: str | Path) -> NumericMoleculeCache:
    return NumericMoleculeCache.build(
        smiles,
        path,
        names=mordred_names(),
        vector_fn=mordred_vector,
        metadata={"kind": "mordred_2d", "mordred_version": _package_version("mordredcommunity")},
    )


@dataclass(frozen=True)
class TrainOnlyFeatureFilter:
    """Feature keep-mask learned exclusively from a training matrix."""

    names: tuple[str, ...]
    keep_indices: tuple[int, ...]
    missing_fraction: tuple[float, ...]
    variance: tuple[float, ...]
    missing_threshold: float
    variance_threshold: float

    @classmethod
    def fit(
        cls,
        train_matrix: np.ndarray,
        feature_names: Iterable[str],
        *,
        missing_threshold: float = 0.20,
        variance_threshold: float = 1e-12,
    ) -> "TrainOnlyFeatureFilter":
        names = tuple(feature_names)
        matrix = np.asarray(train_matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(names):
            raise ValueError("feature matrix/name shape mismatch")
        finite = np.isfinite(matrix)
        missing = 1.0 - finite.mean(axis=0)
        clean = np.where(finite, matrix, np.nan)
        counts = finite.sum(axis=0)
        means = np.divide(
            np.nansum(clean, axis=0),
            counts,
            out=np.full(matrix.shape[1], np.nan, dtype=float),
            where=counts > 0,
        )
        centered = np.where(finite, matrix - means[None, :], np.nan)
        variance = np.divide(
            np.nansum(centered**2, axis=0),
            counts,
            out=np.full(matrix.shape[1], np.nan, dtype=float),
            where=counts > 0,
        )
        keep = np.isfinite(variance) & (missing <= missing_threshold) & (variance > variance_threshold)
        if not np.any(keep):
            raise ValueError("train-only feature filtering removed every feature")
        return cls(
            names=names,
            keep_indices=tuple(np.flatnonzero(keep).tolist()),
            missing_fraction=tuple(missing.tolist()),
            variance=tuple(np.nan_to_num(variance, nan=0.0).tolist()),
            missing_threshold=missing_threshold,
            variance_threshold=variance_threshold,
        )

    @property
    def kept_names(self) -> list[str]:
        return [self.names[index] for index in self.keep_indices]

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix, dtype=np.float32)[:, self.keep_indices].copy()
        values[~np.isfinite(values)] = np.nan
        return values

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.names),
            "kept_names": self.kept_names,
            "keep_indices": list(self.keep_indices),
            "missing_fraction": list(self.missing_fraction),
            "variance": list(self.variance),
            "missing_threshold": self.missing_threshold,
            "variance_threshold": self.variance_threshold,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "TrainOnlyFeatureFilter":
        """Restore a filter persisted by a training run."""

        return cls(
            names=tuple(value["feature_names"]),
            keep_indices=tuple(int(index) for index in value["keep_indices"]),
            missing_fraction=tuple(float(item) for item in value["missing_fraction"]),
            variance=tuple(float(item) for item in value["variance"]),
            missing_threshold=float(value["missing_threshold"]),
            variance_threshold=float(value["variance_threshold"]),
        )


def _temperature_matrix(
    frame: pd.DataFrame,
    train_stats: dict | None = None,
    *,
    include_extra: bool = False,
) -> tuple[np.ndarray, list[str]]:
    temperature = pd.to_numeric(frame["Temperature_K"], errors="coerce").to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = [temperature, 1.0 / temperature]
        names = ["Temperature_K", "inverse_T_K"]
        if include_extra:
            if train_stats is None:
                raise ValueError("extra temperature features require train-only temperature_stats")
            train_mean = float(train_stats["mean"])
            train_std = float(train_stats["std"])
            train_std = train_std if train_std > 0 else 1.0
            values.extend([temperature**2, (temperature - train_mean) / train_std])
            names.extend(["Temperature_K_squared", "Temperature_centered_scaled"])
    return np.column_stack(values).astype(np.float32), names


def _pair_matrix(solute_desc: np.ndarray, solvent_desc: np.ndarray) -> np.ndarray:
    # The first ten columns are the stable RDKit descriptor contract used by
    # the existing baseline cache.
    if solute_desc.shape[1] < 10 or solvent_desc.shape[1] < 10:
        raise ValueError("pair features require the stable ten-descriptor prefix")
    sdesc, vdesc = solute_desc[:, :10], solvent_desc[:, :10]
    return np.column_stack(
        [
            np.abs(sdesc[:, 1] - vdesc[:, 1]),
            sdesc[:, 0] / np.maximum(vdesc[:, 0], 1e-12),
            np.abs(sdesc[:, 2] - vdesc[:, 2]),
            sdesc[:, 3] * vdesc[:, 4],
            sdesc[:, 4] * vdesc[:, 3],
            np.abs(sdesc[:, 7] / np.maximum(sdesc[:, 6], 1e-12) - vdesc[:, 7] / np.maximum(vdesc[:, 6], 1e-12)),
            np.abs(sdesc[:, 2] / np.maximum(sdesc[:, 0], 1e-12) - vdesc[:, 2] / np.maximum(vdesc[:, 0], 1e-12)),
            sdesc[:, 1] * vdesc[:, 1],
            sdesc[:, 2] * vdesc[:, 2],
        ]
    ).astype(np.float32)


def make_v5_feature_matrix(
    frame: pd.DataFrame,
    *,
    molecule_cache: MoleculeFeatureCache,
    rdkit_cache: NumericMoleculeCache | None = None,
    mordred_cache: NumericMoleculeCache | None = None,
    maccs_cache: NumericMoleculeCache | None = None,
    feature_set: str = "A",
    include_pair_features: bool = False,
    temperature_stats: dict | None = None,
    include_extra_temperature: bool = False,
    allow_compute_missing: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build V5 features before train-only filtering.

    A = existing ten-descriptor solute/solvent + T/1T; B adds all RDKit 2-D;
    C adds Mordred 2-D; D/E add solute/solvent Morgan; F adds both MACCS.
    """

    feature_set = feature_set.upper()
    if feature_set not in set("ABCDEF"):
        raise ValueError(f"unknown V5 feature set: {feature_set}")
    smiles_solute = frame["canonical_solute_smiles"].astype(str)
    smiles_solvent = frame["canonical_solvent_smiles"].astype(str)
    solute_desc = molecule_cache.descriptors_for(smiles_solute, allow_compute_missing=allow_compute_missing)
    solvent_desc = molecule_cache.descriptors_for(smiles_solvent, allow_compute_missing=allow_compute_missing)
    parts = [solute_desc, solvent_desc]
    names = [f"solute_{name}" for name in DESCRIPTOR_NAMES] + [f"solvent_{name}" for name in DESCRIPTOR_NAMES]
    temperature, temperature_names = _temperature_matrix(
        frame, temperature_stats, include_extra=include_extra_temperature
    )
    parts.append(temperature)
    names.extend(temperature_names)

    if feature_set in set("BCDEF"):
        if rdkit_cache is None:
            raise ValueError("feature sets B-F require rdkit_cache")
        parts.extend(
            [
                rdkit_cache.matrix_for(
                    smiles_solute, vector_fn=rdkit_full_vector, allow_compute_missing=allow_compute_missing
                ),
                rdkit_cache.matrix_for(
                    smiles_solvent, vector_fn=rdkit_full_vector, allow_compute_missing=allow_compute_missing
                ),
            ]
        )
        names.extend([f"solute_rdkit_{name}" for name in rdkit_cache.names])
        names.extend([f"solvent_rdkit_{name}" for name in rdkit_cache.names])
    if feature_set in set("CDEF"):
        if mordred_cache is None:
            raise ValueError("feature sets C-F require mordred_cache")
        parts.extend(
            [
                mordred_cache.matrix_for(
                    smiles_solute, vector_fn=mordred_vector, allow_compute_missing=allow_compute_missing
                ),
                mordred_cache.matrix_for(
                    smiles_solvent, vector_fn=mordred_vector, allow_compute_missing=allow_compute_missing
                ),
            ]
        )
        names.extend([f"solute_mordred_{name}" for name in mordred_cache.names])
        names.extend([f"solvent_mordred_{name}" for name in mordred_cache.names])
    if feature_set in {"D", "E", "F"}:
        parts.append(
            molecule_cache.fingerprints_for(smiles_solute, allow_compute_missing=allow_compute_missing).astype(
                np.float32
            )
        )
        names.extend([f"solute_Morgan_r{molecule_cache.config.radius}_{i}" for i in range(molecule_cache.config.n_bits)])
    if feature_set in {"E", "F"}:
        parts.append(
            molecule_cache.fingerprints_for(smiles_solvent, allow_compute_missing=allow_compute_missing).astype(
                np.float32
            )
        )
        names.extend([f"solvent_Morgan_r{molecule_cache.config.radius}_{i}" for i in range(molecule_cache.config.n_bits)])
    if feature_set == "F":
        if maccs_cache is None:
            raise ValueError("feature set F requires maccs_cache")
        parts.extend(
            [
                maccs_cache.matrix_for(
                    smiles_solute, vector_fn=maccs_vector, allow_compute_missing=allow_compute_missing
                ),
                maccs_cache.matrix_for(
                    smiles_solvent, vector_fn=maccs_vector, allow_compute_missing=allow_compute_missing
                ),
            ]
        )
        names.extend([f"solute_{name}" for name in maccs_cache.names])
        names.extend([f"solvent_{name}" for name in maccs_cache.names])
    if include_pair_features:
        pair = _pair_matrix(solute_desc, solvent_desc)
        parts.append(pair)
        names.extend(pair_feature_names() + ["LogP_solute_x_solvent", "TPSA_solute_x_solvent"])
    return np.column_stack(parts).astype(np.float32), names
