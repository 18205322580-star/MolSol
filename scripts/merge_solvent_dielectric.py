"""Merge solvent dielectric constants into combined dataset.

Outputs:
 - data/solvent_properties.csv (overwrites/updates)
 - data/combined_with_solvent_props.csv
 - results/unmatched_solvents.txt

Run: python scripts/merge_solvent_dielectric.py
"""
import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(ROOT, 'data')
RESULTS_DIR = os.path.join(ROOT, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

combined_path = os.path.join(DATA_DIR, 'combined_solubility.csv')
if not os.path.exists(combined_path):
    raise SystemExit(f'Combined dataset not found at {combined_path}')

comb = pd.read_csv(combined_path)
# Normalize solvent names
comb['solvent_norm'] = comb['solvent'].astype(str).str.strip().str.lower()
unique_solvents = sorted(comb['solvent_norm'].unique())
print('Unique solvents found:', len(unique_solvents))

# Default dielectric mapping (common solvents)
DIELECTRIC = {
    'water': 78.5,
    'methanol': 33.0,
    'ethanol': 24.3,
    'acetonitrile': 37.5,
    'dimethyl sulfoxide': 46.7,
    'dmso': 46.7,
    'dms o': 46.7,
    'acetone': 20.7,
    'ethyl acetate': 6.02,
    'chloroform': 4.81,
    'toluene': 2.38,
    'hexane': 1.89,
    'n,n-dimethylformamide': 36.7,
    'dmf': 36.7,
    'isopropanol': 20.1,
    'propanol': 20.1,
    'n-butanol': 17.5,
    'dichloromethane': 9.08,
    'dcm': 9.08,
    'benzene': 2.28,
}

# Build solvent properties table
rows = []
unmatched = []
for s in unique_solvents:
    val = None
    if s in DIELECTRIC:
        val = DIELECTRIC[s]
    else:
        # try simple normalizations
        s2 = s.replace('-', ' ').replace('_', ' ').strip()
        if s2 in DIELECTRIC:
            val = DIELECTRIC[s2]
        else:
            # try remove spaces
            if s.replace(' ', '') in DIELECTRIC:
                val = DIELECTRIC[s.replace(' ', '')]
    rows.append({'solvent': s, 'dielectric': val})
    if val is None:
        unmatched.append(s)

solv_df = pd.DataFrame(rows)
solv_out = os.path.join(DATA_DIR, 'solvent_properties.csv')
solv_df.to_csv(solv_out, index=False)
print('Wrote solvent properties to', solv_out)

# Merge into combined
comb_merged = comb.merge(solv_df, left_on='solvent_norm', right_on='solvent', how='left', suffixes=(None, '_solv'))
# drop helper columns
comb_merged = comb_merged.drop(columns=['solvent_norm', 'solvent_solv'])
combined_out = os.path.join(DATA_DIR, 'combined_with_solvent_props.csv')
comb_merged.to_csv(combined_out, index=False)
print('Saved combined_with_solvent_props.csv with', len(comb_merged), 'rows')

# Save unmatched solvents for review
unmatched = sorted(set([s for s in unmatched if s and s.strip()]))
num_unmatched = len(unmatched)
with open(os.path.join(RESULTS_DIR, 'unmatched_solvents.txt'), 'w', encoding='utf-8') as f:
    if num_unmatched == 0:
        f.write('All solvents matched to default dielectric mapping.\n')
    else:
        f.write('Unmatched solvents (please review and provide dielectric constants):\n')
        for s in unmatched:
            f.write(s + '\n')
print('Unmatched solvents:', num_unmatched)
print('Sample unmatched (up to 20):', unmatched[:20])
print('Done.')
