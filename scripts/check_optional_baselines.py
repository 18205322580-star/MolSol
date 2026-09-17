#!/usr/bin/env python3
"""Record availability of optional external baseline implementations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.io import REPORTS_DIR, write_json
from src.models.optional import optional_model_status


def main() -> int:
    status = optional_model_status()
    result = {
        "tracks": status,
        "target_contract": {
            "primary": "log10_mole_fraction",
            "external_target_must_be_recorded": True,
            "different_target_is_secondary_only": True,
        },
        "policy": "No unverified FASTPROP/FASTSOLV substitute and no home-grown toy GNN is reported as Chemprop.",
    }
    write_json(REPORTS_DIR / "optional_baseline_status.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
