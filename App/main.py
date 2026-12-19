"""Diabetes risk demo: FastAPI backend + one HTML page."""
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

APP_DIR = Path(__file__).parent
# the file contains the preprocessing AND the model (saved in step 9)
model = joblib.load(APP_DIR.parent / "BRFSS_2015" / "diabetes_model.joblib")

YesNo = Literal[0, 1]


class Person(BaseModel):
    """One respondent. Names and codes are the same as in the training data.
    None means "don't know": the model's pipeline fills it in."""
    model_config = ConfigDict(extra="forbid")

    # body and general health
    BMI: Optional[float] = Field(None, ge=12, le=80)
    GenHealth: int = Field(ge=1, le=5)
    PhysHealthDays: int = Field(ge=0, le=30)
    MentHealthDays: int = Field(ge=0, le=30)
    AgeGroup: int = Field(ge=1, le=13)
    Male: YesNo
    # medical history
    HighBP: Optional[YesNo] = None
    HighChol: Optional[YesNo] = None
    CholCheck: Optional[Literal[1, 2, 3]] = None
    Stroke: YesNo
    HeartDisease: YesNo
    KidneyDisease: YesNo
    COPD: YesNo
    Arthritis: YesNo
    Depression: YesNo
    Asthma: YesNo
    DiffWalk: YesNo
    # lifestyle
    Smoker: Optional[Literal[1, 2, 3, 4]] = None
    PhysActivity: YesNo
    HeavyDrinker: YesNo
    Fruits: YesNo
    Veggies: YesNo
    # social
    Education: Optional[int] = Field(None, ge=1, le=4)
    Income: Optional[int] = Field(None, ge=1, le=5)
    Race: Optional[int] = Field(None, ge=1, le=5)
    Marital: Optional[int] = Field(None, ge=1, le=6)
    HealthPlan: YesNo
    NoDocBcCost: YesNo


app = FastAPI(title="Diabetes Risk Demo")


@app.get("/")
def home():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.post("/predict")
def predict(person: Person):
    # a table with one row; None becomes NaN so the imputer can fill it
    row = pd.DataFrame([person.model_dump()]).astype(float)
    score = float(model.predict_proba(row[list(model.feature_names_in_)])[0, 1])
    return {"score": round(score, 3), "at_risk": bool(model.predict(row[list(model.feature_names_in_)])[0])}
