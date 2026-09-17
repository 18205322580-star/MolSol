"""I/O and deterministic identifiers for the MolSol data contract."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
REPORTS_DIR = ROOT / "reports"

RAW_FILES = (
    "BigSolDBv2.2.csv",
    "BigSolDBv2.2_methods.csv",
    "BigSolDBv2.2_solid_forms.csv",
    "BigSolDBv2.2_gamma.csv",
    "BigSolDBv2.2_densities.csv",
)


def hash_file(path: str | Path, algorithm: str = "sha256", chunk_size: int = 1 << 20) -> str:
    """Return a streaming digest for *path*."""

    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_hashes(path: str | Path) -> dict[str, str | int]:
    path = Path(path)
    return {
        "size": path.stat().st_size,
        "md5": hash_file(path, "md5"),
        "sha256": hash_file(path, "sha256"),
    }


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV while preserving source text columns as strings when useful."""

    defaults = {"low_memory": False}
    defaults.update(kwargs)
    return pd.read_csv(path, **defaults)


def require_raw_files(names: Iterable[str] = RAW_FILES) -> None:
    missing = [name for name in names if not (RAW_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing raw dataset files: " + ", ".join(missing) + ". Run scripts/download_bigsoldb.py."
        )


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def stable_sample_id(
    row: pd.Series | dict,
    *,
    index: int | None = None,
    digest_size: int = 16,
) -> str:
    """Build an ID from source-defining fields, not the mutable DataFrame index.

    The row index is included only when exact source rows are otherwise
    indistinguishable. This keeps duplicate measurements as separate samples.
    """

    get = row.get
    values = [
        str(get("canonical_solute_smiles", get("SMILES_Solute", ""))),
        str(get("canonical_solvent_smiles", get("SMILES_Solvent", ""))),
        str(get("Temperature_K", "")),
        str(get("Source", "")),
        str(get("solid_form_label", "")),
        str(get("Solubility(mole_fraction)", "")),
        "" if index is None else str(index),
    ]
    payload = "\x1f".join(values).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=digest_size).hexdigest()


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))

