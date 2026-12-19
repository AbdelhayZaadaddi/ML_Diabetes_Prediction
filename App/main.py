"""Diabetes risk demo: FastAPI backend + one HTML page."""
import csv
import io
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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


# ---------- CSV files ----------
COLUMNS = list(Person.model_fields)
MAX_BYTES = 5_000_000


def check_row(raw, decimal_comma):
    """Turn one CSV row (text) into numbers. Empty cells mean "don't know".
    Returns (values, error message)."""
    values = {}
    for name in COLUMNS:
        text = (raw.get(name) or "").strip()
        if text == "" or text.lower() == "nan":
            continue
        try:
            number = float(text.replace(",", ".") if decimal_comma else text)
        except ValueError:
            return None, f"{name}: not a number"
        values[name] = int(number) if number.is_integer() else number
    if not values:
        return None, "empty row"
    try:
        Person.model_validate(values)          # same range checks as the form
    except ValidationError as e:
        # empty cells are allowed in a file, so ignore "missing" errors
        bad = [f'{x["loc"][0]} = {x["input"]} ({x["msg"].replace("Input should be", "must be")})'
               for x in e.errors() if x["type"] != "missing"]
        if bad:
            return None, "; ".join(bad)
    return values, ""


@app.get("/template.csv")
def template():
    example = dict.fromkeys(COLUMNS, 0)
    example.update(BMI=27.5, GenHealth=3, AgeGroup=7, CholCheck=1, Smoker=4, PhysActivity=1,
                   Fruits=1, Veggies=1, Education=4, Income=5, Race=1, Marital=1, HealthPlan=1)
    text = ",".join(COLUMNS) + "\n" + ",".join(str(example[c]) for c in COLUMNS) + "\n"
    return Response(text, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=template.csv"})


@app.post("/predict_csv")
def predict_csv(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is bigger than 5 MB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "Save the file as CSV UTF-8.")

    # Excel in French uses ";" between columns and "," for decimals
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    reader.fieldnames = [n.strip() for n in reader.fieldnames or []]
    missing = [c for c in COLUMNS if c not in reader.fieldnames]
    if missing:
        raise HTTPException(400, "Missing columns: " + ", ".join(missing))
    rows = list(reader)
    if not rows:
        raise HTTPException(400, "The file has no data rows.")

    checked = [check_row(r, delimiter == ";") for r in rows]
    good = [i for i, (values, _) in enumerate(checked) if values is not None]
    results = [{"row": i + 1, "score": None, "at_risk": None, "error": err}
               for i, (_, err) in enumerate(checked)]
    if good:
        table = pd.DataFrame([checked[i][0] for i in good])
        table = table.reindex(columns=list(model.feature_names_in_)).astype(float)
        for i, score, risk in zip(good, model.predict_proba(table)[:, 1], model.predict(table)):
            results[i].update(score=round(float(score), 3), at_risk=int(risk))
    return {"total": len(rows), "scored": len(good),
            "at_risk": sum(r["at_risk"] == 1 for r in results), "results": results}
