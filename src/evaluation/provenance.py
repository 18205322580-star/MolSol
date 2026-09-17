"""Run and result provenance helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def git_revision(root: str | Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNCOMMITTED_OR_NOT_A_GIT_CHECKOUT"


def hash_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def make_provenance(root: str | Path, *, config: dict, dataset_hash: str, split_manifest_hash: str, seed: int | None, model_parameters: dict) -> dict:
    root = Path(root)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "BigSolDB 2.2",
        "dataset_hash": dataset_hash,
        "split_manifest_hash": split_manifest_hash,
        "git_commit": git_revision(root),
        "python_version": sys.version,
        "platform": platform.platform(),
        "seed": seed,
        "config": config,
        "model_parameters": model_parameters,
    }


def write_provenance(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
