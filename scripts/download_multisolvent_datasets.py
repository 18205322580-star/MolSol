"""下载公开的多溶剂溶解度数据集（Zenodo直链）。

目前包含：
- BigSolDB (单一溶剂)
- BigSolDB v2.0 (单一溶剂 + 更多字段)
- MixtureSolDB (二元混合溶剂)

用法：
  python scripts/download_multisolvent_datasets.py

输出：
  data/external/BigSolDB.csv
  data/external/BigSolDBv2.0.csv
  data/external/MixtureSolDB.csv
"""

from __future__ import annotations

import os
import sys
import urllib.request


ZENODO_FILES = {
    "BigSolDB": "https://zenodo.org/api/records/6984601/files/BigSolDB.csv/content",
    "BigSolDBv2.0": "https://zenodo.org/api/records/15094979/files/BigSolDBv2.0.csv/content",
    "MixtureSolDB": "https://zenodo.org/api/records/18234735/files/MixtureSolDB.csv/content",
}


def _download(url: str, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def reporthook(block_num: int, block_size: int, total_size: int):
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(100.0, downloaded * 100.0 / total_size)
        sys.stdout.write(f"\r  {pct:6.2f}%  {downloaded/1e6:8.1f}MB / {total_size/1e6:8.1f}MB")
        sys.stdout.flush()

    tmp_path = out_path + ".part"
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"[SKIP] Exists: {out_path}")
        return

    print(f"[DOWN] {url}")
    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=reporthook)
        sys.stdout.write("\n")
        sys.stdout.flush()
        os.replace(tmp_path, out_path)
        print(f"[OK]  Saved: {out_path}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main() -> None:
    out_dir = os.path.join("data", "external")
    os.makedirs(out_dir, exist_ok=True)

    for name, url in ZENODO_FILES.items():
        out_path = os.path.join(out_dir, f"{name}.csv")
        _download(url, out_path)


if __name__ == "__main__":
    main()
