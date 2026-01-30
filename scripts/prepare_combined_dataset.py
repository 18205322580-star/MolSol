"""Prepare the combined dataset with solvent properties for training experiments.

Generates:
- data/graphs_with_dielectric.pt  (pickled dict of train/val/test graphs)
- data/combined_features_table.csv (full dataframe used after filtering invalid SMILES)
- data/train.csv / data/val.csv / data/test.csv (dataframes for splits)
- data/splits_summary.json (counts and sample smiles)

Usage:
    python scripts/prepare_combined_dataset.py --max-samples 2000
"""

import argparse
import os
import sys
import json
from rdkit import Chem
import pandas as pd

# Ensure repo root is on sys.path when running from scripts/
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# We'll attempt to import graph conversion helper at runtime; if PyG is not installed
# we fall back to a tabular-only pipeline (still generates CSV splits and summaries).
try:
    import torch
    from data_utils import load_combined_dataset
    HAVE_PYG = True
except Exception:
    HAVE_PYG = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--combined-path', default='data/combined_with_solvent_props.csv')
    parser.add_argument('--test-size', type=float, default=0.1)
    parser.add_argument('--val-size', type=float, default=0.1)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--out-dir', default='data')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if HAVE_PYG:
        train_graphs, val_graphs, test_graphs, train_df, val_df, test_df = load_combined_dataset(
            combined_path=args.combined_path,
            test_size=args.test_size,
            val_size=args.val_size,
            max_samples=args.max_samples
        )

        # Save graphs (torch.save)
        graphs_path = os.path.join(args.out_dir, 'graphs_with_dielectric.pt')
        torch.save({
            'train_graphs': train_graphs,
            'val_graphs': val_graphs,
            'test_graphs': test_graphs
        }, graphs_path)

        # Save tabular CSVs
        train_csv = os.path.join(args.out_dir, 'train.csv')
        val_csv = os.path.join(args.out_dir, 'val.csv')
        test_csv = os.path.join(args.out_dir, 'test.csv')
        full_csv = os.path.join(args.out_dir, 'combined_features_table.csv')

        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)

        # Save full filtered table (concatenate)
        full_df = train_df.copy()
        full_df = full_df.append(val_df, ignore_index=True).append(test_df, ignore_index=True)
        full_df.to_csv(full_csv, index=False)

    else:
        # Fallback: no PyG. Create tabular-only splits and filter invalid SMILES using RDKit
        print('[WARN] torch_geometric not available, running tabular-only preparation...')
        df = pd.read_csv(args.combined_path)

        # Keep required columns
        required_cols = ['smiles', 'logS', 'dielectric', 'temp']
        for c in required_cols:
            if c not in df.columns:
                raise ValueError(f'Missing required column: {c}')

        # Optional sampling
        if args.max_samples is not None and args.max_samples < len(df):
            df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)

        # Validate SMILES with RDKit
        valid_idx = []
        for i, s in enumerate(df['smiles'].values):
            if Chem.MolFromSmiles(s) is not None:
                valid_idx.append(i)
        df_valid = df.iloc[valid_idx].reset_index(drop=True)

        # Split
        import numpy as np
        n = len(df_valid)
        rng = np.random.default_rng(42)
        idx = np.arange(n)
        rng.shuffle(idx)

        n_test = int(np.floor(args.test_size * n))
        n_val = int(np.floor((args.val_size / (1 - args.test_size)) * (n - n_test)))
        n_train = n - n_test - n_val

        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]

        train_df = df_valid.iloc[train_idx].reset_index(drop=True)
        val_df = df_valid.iloc[val_idx].reset_index(drop=True)
        test_df = df_valid.iloc[test_idx].reset_index(drop=True)

        train_csv = os.path.join(args.out_dir, 'train.csv')
        val_csv = os.path.join(args.out_dir, 'val.csv')
        test_csv = os.path.join(args.out_dir, 'test.csv')
        full_csv = os.path.join(args.out_dir, 'combined_features_table.csv')

        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)
        df_valid.to_csv(full_csv, index=False)

        full_df = df_valid

    # Save splits summary
    summary = {
        'n_total': len(full_df),
        'n_train': len(train_df),
        'n_val': len(val_df),
        'n_test': len(test_df),
        'sample_train_smiles': train_df['smiles'].head(10).tolist(),
        'sample_val_smiles': val_df['smiles'].head(10).tolist(),
        'sample_test_smiles': test_df['smiles'].head(10).tolist()
    }

    summary_path = os.path.join(args.out_dir, 'splits_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n[OK] Feature preparation complete ✅')
    if HAVE_PYG:
        print(f"  - Graphs saved to: {graphs_path}")
    else:
        print("  - Graphs not created (torch_geometric not available)")
    print(f"  - Train/Val/Test CSVs: {train_csv}, {val_csv}, {test_csv}")
    print(f"  - Full features table: {full_csv}")
    print(f"  - Splits summary: {summary_path}\n")


if __name__ == '__main__':
    main()
