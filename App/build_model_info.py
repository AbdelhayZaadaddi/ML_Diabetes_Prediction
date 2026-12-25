"""Computes the numbers shown in the "Model & data" tab -> static/model_info.json.
Run it again only if the model or the data changes:  python build_model_info.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from main import COMMON

APP = Path(__file__).parent
DATA = APP.parent / "BRFSS_2015"
model = joblib.load(DATA / "diabetes_model.joblib")
df = pd.read_csv(DATA / "diabetes_clean_2015.csv")
features = list(model.feature_names_in_)

# same split as in the notebooks
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["target"], test_size=0.2, stratify=df["target"], random_state=42)
y_bin = (y_test > 0).astype(int)
pred = model.predict(X_test)
risk = model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_bin, risk)
grid = np.linspace(0, 1, 51)

imp = permutation_importance(model, X_test, y_bin, scoring="roc_auc", n_repeats=5, random_state=42)
importance = sorted(zip(features, imp.importances_mean), key=lambda x: -x[1])


def rate(groups, labels):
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
counts = df["target"].value_counts()

info = {
    "rows": len(df), "features": len(features), "train": len(X_train), "test": len(X_test),
    "scores": {"Recall": recall_score(y_bin, pred), "Precision": precision_score(y_bin, pred),
               "F1": f1_score(y_bin, pred), "ROC-AUC": roc_auc_score(y_bin, risk),
               "Accuracy": accuracy_score(y_bin, pred)},
    "confusion": confusion_matrix(y_bin, pred).tolist(),
    "roc": [[round(float(x), 3), round(float(y), 3)] for x, y in zip(grid, np.interp(grid, fpr, tpr))],
    "importance": [{"label": meaning[k], "value": round(float(v), 4)} for k, v in importance[:10]],
    # cross-validation results copied from the step 2 notebook (3 classes)
    "compared": [{"label": n, "value": v} for n, v in [
        ("Random Forest", .428), ("Logistic Regression", .427), ("HistGradientBoosting", .422),
        ("Decision Tree", .407), ("Baseline (always No)", .307)]],
    "classes": [{"label": n, "value": int(counts[i])} for i, n in enumerate(["No diabetes", "Pre-diabetes", "Diabetes"])],
    "byAge": rate(df["AgeGroup"], ages),
    "byHealth": rate(df["GenHealth"], ["Excellent", "Very good", "Good", "Fair", "Poor"]),
    "byBMI": rate(pd.cut(df["BMI"], [0, 18.5, 25, 30, 35, 40, 100], right=False),
                  ["Under 18.5", "18.5-25", "25-30", "30-35", "35-40", "40 and over"]),
    "common": {label: round(float(has(df[column].dropna()).mean()), 4) for label, column, has in COMMON},
    "columns": [{"name": c, "meaning": meaning[c], "missing": round(float(df[c].isna().mean()), 4)} for c in features],
}
info["scores"] = {k: round(float(v), 3) for k, v in info["scores"].items()}
(APP / "static" / "model_info.json").write_text(json.dumps(info))
print(info["scores"], info["confusion"])
