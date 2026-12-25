"""Entraînement des 5 modèles sur BRFSS 2011. À placer dans BRFSS_2011/ avec 2011.csv."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Étape 1 : variables et codes "ne sait pas / refus" de chaque colonne
YN = [7, 9]
CODES = {
    # numériques
    '_BMI5': [], 'PHYSHLTH': [77, 99], 'MENTHLTH': [77, 99],
    # ordinales
    'GENHLTH': YN, '_AGEG5YR': [14], '_EDUCAG': [9], '_INCOMG': [9],
    # nominales
    '_SMOKER3': [9], '_RACEGR2': [9], 'MARITAL': [9],
    # binaires
    '_RFHYPE5': [9], '_RFCHOL': [9], '_CHOLCHK': [9], 'CVDSTRK3': YN, 'CVDINFR4': YN,
    'CVDCRHD4': YN, 'CHCKIDNY': YN, 'CHCCOPD': YN, 'CHCCOPD1': YN, 'HAVARTH3': YN,
    'ADDEPEV2': YN, 'ASTHMA3': YN, '_TOTINDA': [9], '_RFDRHV4': [9], '_FRTLT1': [9],
    '_VEGLT1': [9], 'HLTHPLN1': YN, 'MEDCOST': YN, 'SEX': [],
}
NUM = ['_BMI5', 'PHYSHLTH', 'MENTHLTH']
ORD = ['GENHLTH', '_AGEG5YR', '_EDUCAG', '_INCOMG']
NOM = ['_SMOKER3', '_RACEGR2', 'MARITAL']

# Étape 2 : charger uniquement les colonnes utiles
header = pd.read_csv('2011.csv', nrows=0).columns
features = [c for c in CODES if c in header]
print('Colonnes absentes (ignorées) :', sorted(set(CODES) - set(features)))
df = pd.read_csv('2011.csv', usecols=features + ['DIABETE3'])

# Étape 3 : cible (0 = non, 1 = pré-diabète, 2 = diabète ; grossesse seule = non)
df = df[df['DIABETE3'].isin([1, 2, 3, 4])].copy()
y = df.pop('DIABETE3').map({3: 0, 2: 0, 4: 1, 1: 2}).astype(int)

# Étape 4 : nettoyer les codes spéciaux (88 = zéro jour)
for c in features:
    df[c] = df[c].replace(CODES[c], np.nan)
for c in ['PHYSHLTH', 'MENTHLTH']:
    df[c] = df[c].replace(88, 0)

# Étape 5 : séparer train / test AVANT d'apprendre quoi que ce soit
X_train, X_test, y_train, y_test = train_test_split(
    df[features], y, test_size=0.2, stratify=y, random_state=42)

# Étape 6 : prétraitement (appris sur le train seulement)
num = [c for c in NUM if c in features]
ordi = [c for c in ORD if c in features]
nom = [c for c in NOM if c in features]
binary = [c for c in features if c not in num + ordi + nom]
prep = ColumnTransformer([
    ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
    ('ord', make_pipeline(SimpleImputer(strategy='most_frequent'), StandardScaler()), ordi),
    ('nom', make_pipeline(SimpleImputer(strategy='most_frequent'),
                          OneHotEncoder(handle_unknown='ignore', sparse_output=False)), nom),
    ('bin', SimpleImputer(strategy='most_frequent'), binary),
])

# Étape 7 : les 5 modèles
models = {
    'Baseline': DummyClassifier(strategy='most_frequent'),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'HistGradientBoosting': HistGradientBoostingClassifier(class_weight='balanced', random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                            class_weight='balanced', n_jobs=-1, random_state=42),
}

# Étape 8 : comparer en validation croisée (5 plis) sur le train
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['f1_macro', 'recall_macro', 'roc_auc_ovr']
results, pipes = {}, {}
for name, model in models.items():
    pipes[name] = Pipeline([('prep', prep), ('model', model)])
    s = cross_validate(pipes[name], X_train, y_train, cv=cv, scoring=scoring)
    results[name] = {m: s['test_' + m].mean() for m in scoring}
    print(name, {m: round(v, 3) for m, v in results[name].items()})

table = pd.DataFrame(results).T.sort_values('f1_macro', ascending=False)
print(table.round(3))
table.to_csv('resultats_2011.csv')

# Étape 9 : évaluer UNE fois le meilleur modèle sur le test
best = table.index[0]
pred = pipes[best].fit(X_train, y_train).predict(X_test)
print('\nMeilleur modèle :', best)
print(classification_report(y_test, pred, digits=3, zero_division=0))
print(confusion_matrix(y_test, pred))
