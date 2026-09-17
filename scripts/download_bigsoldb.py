#!/usr/bin/env python3
"""Download and verify the immutable BigSolDB 2.2 Zenodo files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
API_TEMPLATE = "https://zenodo.org/api/records/{record_id}"


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "molsol/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def digest(path: Path, name: str) -> str:
    import hashlib

    h = hashlib.new(name)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_resume(url: str, destination: Path, expected_size: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.exists() and destination.stat().st_size == expected_size:
        return
    if destination.exists():
        if partial.exists():
            partial.unlink()
        destination.replace(partial)

    start = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "molsol/0.1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as exc:
        if start and exc.code == 416:
            partial.unlink(missing_ok=True)
            return download_with_resume(url, destination, expected_size)
        raise

    # If a proxy/server ignores Range, restart rather than corrupting the file.
    append = start > 0 and getattr(response, "status", 200) == 206
    mode = "ab" if append else "wb"
    if not append:
        start = 0
    with response, partial.open(mode) as handle:
        copied = start
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            copied += len(chunk)
            if copied % (10 << 20) < len(chunk) or copied == expected_size:
                print(f"  {destination.name}: {copied}/{expected_size} bytes", flush=True)
    if partial.stat().st_size != expected_size:
        raise IOError(
            f"incomplete download for {destination.name}: {partial.stat().st_size} != {expected_size}"
        )
    os.replace(partial, destination)


def make_readonly(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-id", default="22648301")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    record = fetch_json(API_TEMPLATE.format(record_id=args.record_id))
    files = {item["key"]: item for item in record["files"]}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    observations = {
        "record_id": record["id"],
        "doi": record.get("doi"),
        "conceptdoi": record.get("conceptdoi"),
        "title": record.get("metadata", {}).get("title"),
        "publication_date": record.get("metadata", {}).get("publication_date"),
        "retrieved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_record_url": f"https://zenodo.org/records/{record['id']}",
        "files": {},
    }

    for filename in sorted(files):
        item = files[filename]
        destination = RAW_DIR / filename
        if not args.verify_only:
            print(f"Downloading {filename} ...", flush=True)
            download_with_resume(item["links"]["self"], destination, int(item["size"]))
        if not destination.exists():
            raise FileNotFoundError(destination)
        observed = {
            "url": item["links"]["self"],
            "expected_size": int(item["size"]),
            "expected_md5": item.get("checksum", "").removeprefix("md5:"),
            "observed_size": destination.stat().st_size,
            "observed_md5": digest(destination, "md5"),
            "observed_sha256": digest(destination, "sha256"),
        }
        if observed["observed_size"] != observed["expected_size"]:
            raise ValueError(f"size mismatch for {filename}: {observed}")
        if observed["expected_md5"] and observed["observed_md5"] != observed["expected_md5"]:
            raise ValueError(f"MD5 mismatch for {filename}: {observed}")
        observations["files"][filename] = observed
        make_readonly(destination)
        print(f"Verified {filename}: md5={observed['observed_md5']} sha256={observed['observed_sha256']}")

    manifest = RAW_DIR / "DATASET_MANIFEST.json"
    manifest.write_text(json.dumps(observations, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

