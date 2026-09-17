"""Explicit status checks for optional model tracks.

The project deliberately does not substitute a home-grown toy GNN for
Chemprop, nor invent a package called FASTPROP/FASTSOLV. This module lets a
run record those tracks as unavailable until an actual implementation is
installed and its target contract is checked.
"""

from __future__ import annotations

import importlib.metadata
from importlib.util import find_spec


def package_status(package: str, *, import_name: str | None = None) -> dict[str, str | bool | None]:
    module = import_name or package
    installed = find_spec(module) is not None
    version = None
    if installed:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "importable; distribution metadata unavailable"
    return {
        "package": package,
        "import_name": module,
        "installed": installed,
        "version": version,
        "status": "AVAILABLE" if installed else "NOT_AVAILABLE",
    }


def optional_model_status() -> dict[str, dict[str, str | bool | None]]:
    return {
        "chemprop": package_status("chemprop"),
        "fastprop": package_status("fastprop"),
        "fastsolv": package_status("fastsolv"),
    }
