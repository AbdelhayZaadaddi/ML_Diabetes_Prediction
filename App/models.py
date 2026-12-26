"""The models that can be chosen in the app.
To add one: it must use the same columns as the form, then run build_model_info.py."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib

APP_DIR = Path(__file__).parent
ROOT = APP_DIR.parent
INFO_DIR = APP_DIR / "static" / "model_info"
DEFAULT = "2015"


@dataclass
class RiskModel:
    key: str
    name: str
    survey: str                 # which data it was trained on
    path: Path
    about: str
    settings: str
    compared: list              # cross-validation results copied from the notebooks
    compared_note: str
    threshold: float = 0.5      # at risk from this score
    model: object = None
    info: dict = field(default_factory=dict)    # test results, from build_model_info.py

    def load(self):
        saved = joblib.load(self.path)
        if isinstance(saved, dict):             # the merged model is saved with its threshold
            self.model, self.threshold = saved["model"], saved["threshold"]
        else:                                   # preprocessing + model
            self.model = saved
        file = INFO_DIR / f"{self.key}.json"
        if file.exists():
            self.info = json.loads(file.read_text())
        return self

    @property
    def features(self):
        return list(self.model.feature_names_in_)

    def scores(self, table):
        """One score between 0 and 1 per row. The columns can be in any order."""
        return self.model.predict_proba(table[self.features].astype(float))[:, 1]


MODELS = {m.key: m.load() for m in [
    RiskModel(
        key="2015", name="BRFSS 2015", survey="BRFSS 2015",
        path=ROOT / "BRFSS_2015" / "diabetes_model.joblib",
        about="Trained on one survey year. Unknown answers are filled with a typical value.",
        settings="learning_rate 0.03, max_leaf_nodes 63, min_samples_leaf 100, l2_regularization 1.0",
        compared=[("Random Forest", .428), ("Logistic Regression", .427), ("HistGradientBoosting", .422),
                  ("Decision Tree", .407), ("Baseline (always No)", .307)],
        compared_note="Macro F1, 3 classes, 5-fold cross-validation (higher is better)"),
    RiskModel(
        key="2011-2015", name="BRFSS 2011–2015 (merged)", survey="BRFSS 2011–2015",
        path=ROOT / "HOFSA" / "diabetes_model_2011_2015.joblib",
        about="Trained on five survey years. Unknown answers are used as they are, without filling them.",
        settings="learning_rate 0.03, max_leaf_nodes 31, min_samples_leaf 20, l2_regularization 10, max_features 0.3",
        compared=[("HistGradientBoosting", .828), ("Random Forest", .826), ("Logistic Regression", .821),
                  ("Decision Tree", .811), ("Baseline (always No)", .500)],
        compared_note="ROC-AUC, 2 classes, 5-fold cross-validation on 300,000 people (higher is better)"),
]}
