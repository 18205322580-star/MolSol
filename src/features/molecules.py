"""RDKit descriptors/fingerprints and a reusable on-disk molecule cache."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors


DESCRIPTOR_NAMES = (
    "MW",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotatableBonds",
    "HeavyAtoms",
    "AromaticRings",
    "FractionCSP3",
    "FormalCharge",
)


@dataclass(frozen=True)
class FeatureConfig:
    radius: int = 2
    n_bits: int = 2048


def molecule_descriptor_vector(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid canonical SMILES: {smiles}")
    return np.asarray(
        [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            rdMolDescriptors.CalcTPSA(molecule),
            Lipinski.NumHDonors(molecule),
            Lipinski.NumHAcceptors(molecule),
            Lipinski.NumRotatableBonds(molecule),
            Lipinski.HeavyAtomCount(molecule),
            rdMolDescriptors.CalcNumAromaticRings(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule),
            Chem.GetFormalCharge(molecule),
        ],
        dtype=np.float32,
    )


def molecule_fingerprint(smiles: str, config: FeatureConfig = FeatureConfig()) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid canonical SMILES: {smiles}")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=config.radius, fpSize=config.n_bits)
    bitvect = generator.GetFingerprint(molecule)
    bits = np.zeros(config.n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bitvect, bits)
    return bits


class MoleculeFeatureCache:
    """A cache keyed by canonical SMILES, never by row position."""

    def __init__(self, smiles: list[str], descriptors: np.ndarray, fingerprints: np.ndarray, config: FeatureConfig):
        self.smiles = smiles
        self.descriptors = descriptors
        self.fingerprints = fingerprints
        self.config = config
        self._index = {smile: i for i, smile in enumerate(smiles)}

    @classmethod
    def build(cls, smiles: Iterable[str], path: str | Path, config: FeatureConfig = FeatureConfig()) -> "MoleculeFeatureCache":
        unique = sorted({str(value) for value in smiles if value is not None and str(value) != "nan"})
        descriptors = np.vstack([molecule_descriptor_vector(smile) for smile in unique]).astype(np.float32)
        fingerprints = np.vstack([molecule_fingerprint(smile, config) for smile in unique]).astype(np.uint8)
        cache = cls(unique, descriptors, fingerprints, config)
        cache.save(path)
        return cache

    @classmethod
    def load(cls, path: str | Path) -> "MoleculeFeatureCache":
        path = Path(path)
        arrays = np.load(path.with_suffix(".npz"))
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        config = FeatureConfig(**metadata["config"])
        return cls(list(metadata["smiles"]), arrays["descriptors"], arrays["fingerprints"], config)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), descriptors=self.descriptors, fingerprints=self.fingerprints)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "smiles": self.smiles,
                    "descriptor_names": list(DESCRIPTOR_NAMES),
                    "config": {"radius": self.config.radius, "n_bits": self.config.n_bits},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    def lookup(self, smiles: str) -> tuple[np.ndarray, np.ndarray]:
        try:
            index = self._index[smiles]
        except KeyError as exc:
            raise KeyError(f"SMILES missing from feature cache: {smiles}") from exc
        return self.descriptors[index], self.fingerprints[index]

    def indices_for(self, smiles: Iterable[str]) -> np.ndarray:
        return np.fromiter((self._index[str(value)] for value in smiles), dtype=np.int64)

    def matrix_for(self, smiles: Iterable[str]) -> np.ndarray:
        """Return cached descriptor rows in the requested molecule order."""

        return self.descriptors[self.indices_for(smiles)]

    def descriptors_for(self, smiles: Iterable[str], *, allow_compute_missing: bool = False) -> np.ndarray:
        """Return descriptors for cached molecules and optionally compute novel molecules on demand."""

        values = []
        for value in smiles:
            key = str(value)
            index = self._index.get(key)
            if index is not None:
                values.append(self.descriptors[index])
            elif allow_compute_missing:
                values.append(molecule_descriptor_vector(key))
            else:
                raise KeyError(f"SMILES missing from feature cache: {key}")
        return np.asarray(values, dtype=np.float32)

    def fingerprints_for(self, smiles: Iterable[str], *, allow_compute_missing: bool = False) -> np.ndarray:
        """Return Morgan fingerprints for cached molecules and optionally compute novel molecules."""

        values = []
        for value in smiles:
            key = str(value)
            index = self._index.get(key)
            if index is not None:
                values.append(self.fingerprints[index])
            elif allow_compute_missing:
                values.append(molecule_fingerprint(key, self.config))
            else:
                raise KeyError(f"SMILES missing from feature cache: {key}")
        return np.asarray(values, dtype=np.uint8)


def build_cache_from_processed(frame: pd.DataFrame, path: str | Path, config: FeatureConfig = FeatureConfig()) -> MoleculeFeatureCache:
    smiles = pd.concat([frame["canonical_solute_smiles"], frame["canonical_solvent_smiles"]], ignore_index=True).dropna()
    return MoleculeFeatureCache.build(smiles.tolist(), path, config)


def pair_feature_names() -> list[str]:
    return [
        "abs_LogP_solute_minus_solvent",
        "MW_ratio_solute_over_solvent",
        "abs_TPSA_solute_minus_solvent",
        "HBD_solute_x_HBA_solvent",
        "HBA_solute_x_HBD_solvent",
        "abs_aromatic_fraction_difference",
        "abs_polarity_density_difference",
    ]


def make_feature_matrix(
    frame: pd.DataFrame,
    cache: MoleculeFeatureCache,
    *,
    include_solute_descriptors: bool = True,
    include_solvent_descriptors: bool = True,
    include_solute_fingerprint: bool = False,
    include_solvent_fingerprint: bool = False,
    include_temperature: bool = True,
    include_pair_features: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Create a fixed feature matrix; no normalization is performed here."""

    solute_indices = cache.indices_for(frame["canonical_solute_smiles"].astype(str))
    solvent_indices = cache.indices_for(frame["canonical_solvent_smiles"].astype(str))
    sdesc = cache.descriptors[solute_indices]
    vdesc = cache.descriptors[solvent_indices]
    sfp = cache.fingerprints[solute_indices]
    vfp = cache.fingerprints[solvent_indices]
    parts: list[np.ndarray] = []
    names: list[str] = []
    if include_solute_descriptors:
        parts.append(sdesc)
        names.extend([f"solute_{name}" for name in DESCRIPTOR_NAMES])
    if include_solvent_descriptors:
        parts.append(vdesc)
        names.extend([f"solvent_{name}" for name in DESCRIPTOR_NAMES])
    if include_solute_fingerprint:
        parts.append(sfp.astype(np.float32))
        names.extend([f"solute_Morgan_r{cache.config.radius}_{i}" for i in range(cache.config.n_bits)])
    if include_solvent_fingerprint:
        parts.append(vfp.astype(np.float32))
        names.extend([f"solvent_Morgan_r{cache.config.radius}_{i}" for i in range(cache.config.n_bits)])
    if include_temperature:
        temperature = pd.to_numeric(frame["Temperature_K"], errors="coerce").to_numpy(dtype=np.float32)
        parts.extend([temperature[:, None], (1.0 / temperature)[:, None]])
        names.extend(["Temperature_K", "inverse_T_K"])
    if include_pair_features:
        pair = np.column_stack(
            [
                np.abs(sdesc[:, 1] - vdesc[:, 1]),
                sdesc[:, 0] / np.maximum(vdesc[:, 0], 1e-12),
                np.abs(sdesc[:, 2] - vdesc[:, 2]),
                sdesc[:, 3] * vdesc[:, 4],
                sdesc[:, 4] * vdesc[:, 3],
                np.abs(sdesc[:, 7] / np.maximum(sdesc[:, 6], 1e-12) - vdesc[:, 7] / np.maximum(vdesc[:, 6], 1e-12)),
                np.abs(sdesc[:, 2] / np.maximum(sdesc[:, 0], 1e-12) - vdesc[:, 2] / np.maximum(vdesc[:, 0], 1e-12)),
            ]
        ).astype(np.float32)
        parts.append(pair)
        names.extend(pair_feature_names())
    if not parts:
        raise ValueError("at least one feature family must be enabled")
    return np.column_stack(parts).astype(np.float32), names
