"""Audit raw AqSolDB sources for solvent/condition information.

Goal
----
We previously observed that our local standardized `data/aqsoldb.csv` contains only
`solvent=water`. This script re-checks *raw* public AqSolDB CSVs and prints:
- available columns
- any candidate solvent/condition columns
- any low-cardinality text columns that contain common solvent tokens

Run:
    python scripts/audit_aqsoldb_raw.py

Notes
-----
If the raw sources do not contain any solvent/condition columns, then AqSolDB is
not suitable for multi-solvent conditional learning. We'll need an alternative
multi-solvent dataset.
"""

from __future__ import annotations

import io
from urllib.request import Request, urlopen

import pandas as pd


CANDIDATE_URLS = [
    # The canonical AqSolDB_public.csv locations often move; keep a few mirrors.
    'https://raw.githubusercontent.com/ppapl/AqSolDB/master/AqSolDB_public.csv',
    'https://raw.githubusercontent.com/ppapl/AqSolDB/master/AqSolDB.csv',
    'https://raw.githubusercontent.com/mcsorkun/AqSolDB/master/data/dataset-A.csv',
]


def download_df(url: str) -> pd.DataFrame:
    req = Request(url, headers={'User-Agent': 'python-urllib/3'})
    with urlopen(req, timeout=25) as r:
        content = r.read()
    try:
        return pd.read_csv(io.BytesIO(content))
    except Exception:
        return pd.read_csv(io.StringIO(content.decode('utf-8', errors='ignore')))


def audit_df(df: pd.DataFrame) -> None:
    print('rows', len(df), 'cols', len(df.columns))
    print('columns:', df.columns.tolist())

    # Candidate metadata columns
    cands = [
        c for c in df.columns
        if any(k in c.lower() for k in ['solv', 'medium', 'assay', 'condition', 'buffer', 'vehicle', 'cosolvent', 'co-solvent', 'temp', 'ph'])
    ]
    print('candidate metadata columns:', cands)

    # Scan low-cardinality object columns for common solvent tokens
    tokens = ['water', 'h2o', 'dmso', 'ethanol', 'methanol', 'acetonitrile', 'buffer']
    for c in df.columns:
        if df[c].dtype != object:
            continue
        s = df[c].astype(str).str.strip().str.lower()
        nunq = int(s.nunique(dropna=True))
        if nunq <= 25:
            top = set(s.value_counts().head(25).index.tolist())
            hits = [t for t in tokens if t in top]
            if hits:
                print(f"LOW-CARD col '{c}' unique={nunq} hits={hits}")


def main() -> None:
    for url in CANDIDATE_URLS:
        try:
            print('\nURL:', url)
            df = download_df(url)
            audit_df(df)
        except Exception as e:
            print('FAIL:', url, type(e).__name__, str(e)[:200])

    # Audit all dataset parts A..I from mcsorkun mirror
    all_cols = set()
    for letter in list('ABCDEFGHI'):
        url = f'https://raw.githubusercontent.com/mcsorkun/AqSolDB/master/data/dataset-{letter}.csv'
        try:
            df = download_df(url)
            all_cols |= set(df.columns)
        except Exception:
            pass
    if all_cols:
        print('\nAll columns across dataset-A..I:', sorted(all_cols))


if __name__ == '__main__':
    main()
