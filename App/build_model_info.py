"""Computes the test results shown in the "Model & data" tab -> static/model_info/<model>.json.
Run it again only if a model or its data changes:
    python build_model_info.py              all the models
    python build_model_info.py 2011-2015    only this one"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from main import COMMON
from models import INFO_DIR, MODELS, ROOT


def data_2015():
    """All the clean data, and the test part (same split as in the notebooks)."""
    df = pd.read_csv(ROOT / "BRFSS_2015" / "diabetes_clean_2015.csv")
    _, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    return df, test


def data_merged():
    """All the clean data, and the test file made by the EDA notebook."""
    folder = ROOT / "HOFSA"
    return pd.read_csv(folder / "diabetes_clean_2011_2015.csv"), pd.read_csv(folder / "test_2011_2015.csv")


DATA = {"2015": data_2015, "2011-2015": data_merged}
IMPORTANCE_ROWS = 100_000       # enough people for a stable ranking, and much faster


def rate(df, groups, labels):
    """Share of people at risk in each group."""
    g = (df["target"] > 0).groupby(groups, observed=True).agg(["mean", "size"])
    return [{"label": labels[i], "value": round(float(m), 4), "n": int(n)}
            for i, (m, n) in enumerate(zip(g["mean"], g["size"]))]


meaning = {
    "BMI": "Body mass index", "PhysHealthDays": "Days of poor physical health (last 30)",
    "MentHealthDays": "Days of poor mental health (last 30)", "GenHealth": "General health, 1 excellent to 5 poor",
    "AgeGroup": "Age in 13 groups", "Education": "Education level, 1 to 4", "Income": "Income group, 1 to 5",
    "Smoker": "Smoking status, 1 daily to 4 never", "CholCheck": "Last cholesterol check, 1 to 3",
    "Race": "Race / ethnicity group", "Marital": "Marital status", "DiffWalk": "Difficulty walking",
    "HighBP": "High blood pressure", "HighChol": "High cholesterol", "Stroke": "Had a stroke",
    "HeartDisease": "Heart disease or attack", "KidneyDisease": "Kidney disease", "COPD": "Lung disease (COPD)",
    "Arthritis": "Arthritis", "Depression": "Depression", "Asthma": "Asthma",
    "PhysActivity": "Exercise in the past month", "HeavyDrinker": "Heavy drinking",
    "Fruits": "Fruit every day", "Veggies": "Vegetables every day", "HealthPlan": "Has health insurance",
    "NoDocBcCost": "Skipped doctor because of cost", "Male": "Sex (1 male, 0 female)",
}
ages = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59",
        "60-64", "65-69", "70-74", "75-79", "80+"]


def build(risk_model):
    df, test = DATA[risk_model.key]()
    features = risk_model.features
    X_test, y = test[features], (test["target"] > 0).astype(int)
    risk = risk_model.scores(X_test)
    pred = (risk >= risk_model.threshold).astype(int)

    fpr, tpr, _ = roc_curve(y, risk)
    grid = np.linspace(0, 1, 51)
    part = X_test if len(X_test) <= IMPORTANCE_ROWS else X_test.sample(IMPORTANCE_ROWS, random_state=42)
    imp = permutation_importance(risk_model.model, part, y[part.index], scoring="roc_auc", n_repeats=5, random_state=42)
    importance = sorted(zip(features, imp.importances_mean), key=lambda x: -x[1])
    counts = df["target"].value_counts()
    scores = {"Recall": recall_score(y, pred), "Precision": precision_score(y, pred), "F1": f1_score(y, pred),
              "ROC-AUC": roc_auc_score(y, risk), "Accuracy": accuracy_score(y, pred)}

    info = {
        "name": risk_model.name, "about": risk_model.about, "settings": risk_model.settings,
        "threshold": risk_model.threshold,
        "rows": len(df), "features": len(features), "train": len(df) - len(test), "test": len(test),
        "scores": {k: round(float(v), 3) for k, v in scores.items()},
        "confusion": confusion_matrix(y, pred).tolist(),
        "roc": [[round(float(x), 3), round(float(v), 3)] for x, v in zip(grid, np.interp(grid, fpr, tpr))],
        "importance": [{"label": meaning[k], "value": round(float(v), 4)} for k, v in importance[:10]],
        "compared": [{"label": n, "value": v} for n, v in risk_model.compared],
        "comparedNote": risk_model.compared_note,
        "classes": [{"label": n, "value": int(counts[i])}
                    for i, n in enumerate(["No diabetes", "Pre-diabetes", "Diabetes"])],
        "byAge": rate(df, df["AgeGroup"], ages),
        "byHealth": rate(df, df["GenHealth"], ["Excellent", "Very good", "Good", "Fair", "Poor"]),
        "byBMI": rate(df, pd.cut(df["BMI"], [0, 18.5, 25, 30, 35, 40, 100], right=False),
                      ["Under 18.5", "18.5-25", "25-30", "30-35", "35-40", "40 and over"]),
        "common": {label: round(float(has(df[column].dropna()).mean()), 4) for label, column, has in COMMON},
        "columns": [{"name": c, "meaning": meaning[c], "missing": round(float(df[c].isna().mean()), 4)}
                    for c in features],
    }
    INFO_DIR.mkdir(exist_ok=True)
    (INFO_DIR / f"{risk_model.key}.json").write_text(json.dumps(info))
    print(risk_model.key, info["scores"], info["confusion"])


if __name__ == "__main__":
    for key in sys.argv[1:] or MODELS:
        build(MODELS[key])
