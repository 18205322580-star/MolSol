import pandas as pd

comb = pd.read_csv('data/combined_solubility.csv')
print('Unique solvents in combined (count):', comb['solvent'].nunique())
sols = sorted(comb['solvent'].dropna().astype(str).str.strip().str.lower().unique())
for s in sols:
    print('-', s)

aq = pd.read_csv('data/aqsoldb.csv')
print('\nUnique solvents in AqSolDB (count):', aq['solvent'].nunique())
sols_a = sorted(aq['solvent'].dropna().astype(str).str.strip().str.lower().unique())
for s in sols_a:
    if s not in sols:
        print('- (Aq only) ', s)
