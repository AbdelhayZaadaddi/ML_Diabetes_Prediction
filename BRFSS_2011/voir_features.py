import pandas as pd

df = pd.read_csv('2011.csv', low_memory=False)
info = pd.DataFrame({
    'vide_%': (df.isna().mean() * 100).round(1),
    'valeurs_differentes': df.nunique()
}).sort_values('vide_%')
info.to_csv('features_2011.csv', index_label='colonne')
print(info[info['vide_%'] < 50].to_string())