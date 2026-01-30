import pandas as pd

aq = pd.read_csv('data/aqsoldb.csv')
comb = pd.read_csv('data/combined_solubility.csv')
print('Aq rows:', len(aq), 'unique smiles:', aq['smiles'].nunique())
print('Combined rows:', len(comb), 'unique smiles:', comb['smiles'].nunique())
print('Sources in combined:')
print(comb['source'].value_counts())
