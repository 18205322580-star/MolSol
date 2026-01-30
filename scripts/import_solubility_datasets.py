"""Import ESOL and attempt to download/import AqSolDB, standardize fields, and save outputs.

Outputs:
  - data/aqsoldb.csv (if downloaded)
  - data/solvent_properties.csv (starter table)
  - data/combined_solubility.csv (merged & standardized)

Run: python scripts/import_solubility_datasets.py
"""
import os
import io
import csv
import json
import sys
import traceback
from urllib.request import urlopen, Request
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(ROOT, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

CANDIDATE_URLS = [
    # common raw repo locations (may change over time)
    'https://raw.githubusercontent.com/ppapl/AqSolDB/master/AqSolDB_public.csv',
    'https://raw.githubusercontent.com/ppapl/AqSolDB/master/AqSolDB.csv',
    'https://raw.githubusercontent.com/LeviKremer/AqSolDB/master/AqSolDB_public.csv',
    'https://raw.githubusercontent.com/AqSolDB/AqSolDB/master/AqSolDB_public.csv',
    'https://raw.githubusercontent.com/yangkevin2/AqSolDB/master/AqSolDB_public.csv',
    'https://raw.githubusercontent.com/jasperdrenth/AqSolDB/master/AqSolDB_public.csv',
    # figshare / direct download (file ids known from records)
    'https://ndownloader.figshare.com/files/972131',
    'https://ndownloader.figshare.com/files/972131?download=1',
    'https://figshare.com/ndownloader/files/972131',
    # older/alternate file ids (may or may not exist)
    'https://ndownloader.figshare.com/files/11360107',
]

SOLVENT_TABLE = [
    # basic solvent properties (dielectric constant at ~20-25°C as a simple descriptor)
    # Values are typical approximate numbers; please review for accuracy if exact properties are needed.
    ('water', 78.5),
    ('methanol', 33.0),
    ('ethanol', 24.3),
    ('acetonitrile', 37.5),
    ('dimethyl sulfoxide', 46.7),
    ('dmsO', 46.7),
    ('acetone', 20.7),
    ('ethyl acetate', 6.02),
    ('chloroform', 4.81),
    ('toluene', 2.38),
    ('hexane', 1.89),
]


def try_download(url):
    try:
        print('Trying', url)
        req = Request(url, headers={'User-Agent': 'python-urllib/3'})
        with urlopen(req, timeout=30) as r:
            content = r.read()
            # Try read as CSV
            df = None
            try:
                df = pd.read_csv(io.BytesIO(content))
            except Exception:
                try:
                    df = pd.read_csv(io.StringIO(content.decode('utf-8', errors='ignore')))
                except Exception:
                    df = None
            return df
    except Exception as e:
        print('Download failed:', e)
        return None


def try_tdc():
    try:
        from tdc.single_pred import ADMET
        print('TDC found: attempting to load AqSolDB via TDC...')
        # ADMET may not be right; try common TDC access
        from tdc import data
        # TDC has a dataset fetch by name in some versions; fallback if not
        try:
            dataset = data.AqSolDB()
            df = dataset.get_dataframe()
            return df
        except Exception:
            print('TDC API different; trying generic single_pred')
            try:
                from tdc.single_pred import SinglePred
                d = SinglePred(name='AqSolDB')
                return d.get_data()  # may be tuple
            except Exception as e:
                print('TDC attempt failed:', e)
                return None
    except Exception as e:
        print('TDC not available or failed:', e)
        return None


def standardize_solubility_df(df, source_name='unknown'):
    # Normalize column names and ensure: smiles, solvent, temp, pH, logS
    df = df.copy()
    # Special handling for ESOL: measured log solubility column has a long name
    if source_name.lower() == 'esol':
        # ESOL uses 'measured log solubility in mols per litre' and 'smiles'
        if 'measured log solubility in mols per litre' in df.columns:
            df = df.rename(columns={'measured log solubility in mols per litre': 'logS'})
        if 'smiles' in df.columns:
            df = df.rename(columns={'smiles': 'smiles'})
    colmap = {}
    for c in df.columns:
        lc = c.lower() if isinstance(c, str) else ''
        if 'smiles' in lc or 'smile' in lc:
            colmap[c] = 'smiles'
        if 'solub' in lc or ('logs' in lc) or ('log' in lc and 's' in lc):
            # attempt to detect solubility column
            if 'log' in lc:
                colmap[c] = 'logS'
            else:
                colmap[c] = 'solubility'
        if 'solvent' in lc:
            colmap[c] = 'solvent'
        if 'temp' in lc or 'temperature' in lc:
            colmap[c] = 'temp'
        if lc.strip() == 'ph' or 'ph' in lc:
            colmap[c] = 'pH'
    df = df.rename(columns=colmap)

    # If only 'solubility' given, try to convert to logS if spec indicates
    if 'solubility' in df.columns and 'logS' not in df.columns:
        # Try to see if values look like logS (small around -10..10) or not
        try:
            vals = pd.to_numeric(df['solubility'].dropna(), errors='coerce')
            if vals.abs().mean() < 10:
                df['logS'] = vals
            else:
                df['logS'] = vals
        except Exception:
            df['logS'] = df['solubility']

    # Ensure essential columns
    if 'smiles' not in df.columns:
        print('Warning: no SMILES column in', source_name)
    if 'logS' not in df.columns and 'solubility' not in df.columns:
        print('Warning: no solubility column found in', source_name)

    # Add missing solvent as water for ESOL-like datasets
    if 'solvent' not in df.columns:
        df['solvent'] = 'water'

    # Ensure numeric columns
    for c in ['temp', 'logS']:
        if c in df.columns:
            df.loc[:, c] = pd.to_numeric(df.loc[:, c], errors='coerce')

    # Fill missing temperature with 25°C (room temperature) if absent
    if 'temp' not in df.columns:
        df['temp'] = 25.0
    else:
        df['temp'] = df['temp'].fillna(25.0)

    # Drop pH column entirely — pH only meaningful in aqueous water assays and
    # we do not use pH as a model input for multi-solvent conditional prediction
    if 'pH' in df.columns:
        df = df.drop(columns=['pH'])

    # Keep only relevant columns (smiles, solvent, temp, logS/solubility)
    keep = ['smiles', 'solvent', 'temp']
    if 'logS' in df.columns:
        keep.append('logS')
    elif 'solubility' in df.columns:
        keep.append('solubility')
    df = df[[c for c in keep if c in df.columns]]
    df['source'] = source_name
    return df


if __name__ == '__main__':
    try:
        # Load ESOL (exists in data/esol.csv)
        esol_path = os.path.join(DATA_DIR, 'esol.csv')
        if os.path.exists(esol_path):
            esol = pd.read_csv(esol_path)
            # ESOL has well-known columns: 'smiles' and 'measured log solubility in mols per litre'
            if 'smiles' in esol.columns and 'measured log solubility in mols per litre' in esol.columns:
                esol_df = pd.DataFrame({
                    'smiles': esol['smiles'].astype(str).str.strip(),
                    'logS': pd.to_numeric(esol['measured log solubility in mols per litre'], errors='coerce'),
                })
                esol_df['solvent'] = 'water'
                # Fill ESOL missing temp as 25°C (room temperature) and do not keep pH
                esol_df['temp'] = 25.0
                if 'pH' in esol_df.columns:
                    esol_df = esol_df.drop(columns=['pH'])
                esol_df['source'] = 'ESOL'
                print('Loaded ESOL with', len(esol_df), 'rows (explicit mapping)')
            else:
                # fallback to generic standardization
                esol_df = standardize_solubility_df(esol, 'ESOL')
                print('Loaded ESOL with', len(esol_df), 'rows (generic)')
        else:
            print('ESOL not found at', esol_path)
            esol_df = pd.DataFrame()

        # Try candidate URLs for AqSolDB
        aq_df = None
        for url in CANDIDATE_URLS:
            df = try_download(url)
            if df is not None and len(df) > 0:
                print('Downloaded AqSolDB from', url, 'rows:', len(df))
                aq_df = standardize_solubility_df(df, 'AqSolDB')
                break

        if aq_df is None:
            # Try canonical GitHub repo mirrors (mcsorkun/AqSolDB contains dataset-A..I.csv)
            print('Attempting to fetch AqSolDB parts from mcsorkun/AqSolDB GitHub raw files...')
            part_dfs = []
            for letter in list('ABCDEFGHI'):
                url = f'https://raw.githubusercontent.com/mcsorkun/AqSolDB/master/data/dataset-{letter}.csv'
                df = try_download(url)
                if df is not None and len(df) > 0:
                    print(f'Got dataset-{letter}.csv with', len(df), 'rows')
                    part_dfs.append(df)
            if len(part_dfs) > 0:
                allparts = pd.concat(part_dfs, ignore_index=True, sort=False)
                aq_df = standardize_solubility_df(allparts, 'AqSolDB')

        if aq_df is None:
            # try TDC as a fallback
            tdf = try_tdc()
            if tdf is not None:
                if isinstance(tdf, tuple) or isinstance(tdf, list):
                    # sometimes returns (smiles, y)
                    try:
                        aq_df = pd.DataFrame(tdf)
                    except Exception:
                        aq_df = None
                else:
                    aq_df = standardize_solubility_df(tdf, 'AqSolDB')

        if aq_df is None:
            print('AqSolDB could not be downloaded automatically. You can download manually and place as data/aqsoldb.csv')
        else:
            out_aq = os.path.join(DATA_DIR, 'aqsoldb.csv')
            aq_df.to_csv(out_aq, index=False)
            print('Saved AqSolDB to', out_aq)

        # Create solvent properties CSV (starter)
        solv_path = os.path.join(DATA_DIR, 'solvent_properties.csv')
        if not os.path.exists(solv_path):
            with open(solv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['solvent', 'dielectric'])
                for name, diel in SOLVENT_TABLE:
                    writer.writerow([name, diel])
            print('Wrote starter solvent_properties.csv')

        # Combine datasets
        parts = []
        if not esol_df.empty:
            parts.append(esol_df)
        if aq_df is not None:
            parts.append(aq_df)
        if len(parts) > 0:
            combined = pd.concat(parts, ignore_index=True, sort=False)
            # Safety: ensure temp filled and drop pH before saving
            if 'temp' in combined.columns:
                combined['temp'] = combined['temp'].fillna(25.0)
            else:
                combined['temp'] = 25.0
            if 'pH' in combined.columns:
                combined = combined.drop(columns=['pH'])
            combined_path = os.path.join(DATA_DIR, 'combined_solubility.csv')
            combined.to_csv(combined_path, index=False)
            print('Saved combined dataset to', combined_path, 'with', len(combined), 'rows')
            # print sample
            print('\nSample rows:\n', combined.head(5).to_string(index=False))
        else:
            print('No datasets available to combine.')

    except Exception:
        print('ERROR during import')
        traceback.print_exc()
