#!/usr/bin/env python3
"""Download the official BigSolDB 2.0 source table for source holdout auditing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_bigsoldb import digest, download_with_resume, fetch_json, make_readonly


def main() -> int:
    record_id = "15094979"
    record = fetch_json(f"https://zenodo.org/api/records/{record_id}")
    output_dir = ROOT / "data" / "raw" / "v2.0"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "record_id": record["id"],
        "doi": record.get("doi"),
        "conceptdoi": record.get("conceptdoi"),
        "title": record.get("metadata", {}).get("title"),
        "publication_date": record.get("metadata", {}).get("publication_date"),
        "retrieved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_record_url": f"https://zenodo.org/records/{record['id']}",
        "files": {},
    }
    for item in sorted(record["files"], key=lambda value: value["key"]):
        destination = output_dir / item["key"]
        print(f"Downloading {destination.name} ...", flush=True)
        download_with_resume(item["links"]["self"], destination, int(item["size"]))
        observed = {
            "url": item["links"]["self"],
            "expected_size": int(item["size"]),
            "expected_md5": item.get("checksum", "").removeprefix("md5:"),
            "observed_size": destination.stat().st_size,
            "observed_md5": digest(destination, "md5"),
            "observed_sha256": digest(destination, "sha256"),
        }
        if observed["observed_size"] != observed["expected_size"] or observed["observed_md5"] != observed["expected_md5"]:
            raise ValueError(f"hash/size mismatch: {observed}")
        manifest["files"][item["key"]] = observed
        make_readonly(destination)
        print(f"Verified {destination.name}: sha256={observed['observed_sha256']}")
    (output_dir / "DATASET_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

