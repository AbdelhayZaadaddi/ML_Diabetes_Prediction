"""Diabetes risk demo: FastAPI backend + one HTML page."""
import csv
import io
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from models import DEFAULT, MODELS, RiskModel

APP_DIR = Path(__file__).parent

YesNo = Literal[0, 1]


class Person(BaseModel):
    """One respondent. Names and codes are the same as in the training data.
    None means "don't know": each model handles it in its own way."""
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
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(APP_DIR / "static" / "index.html")


# ---------- choice of the model ----------
@app.get("/models")
def list_models():
    return {"default": DEFAULT, "models": [
        {"key": m.key, "name": m.name, "survey": m.survey, "about": m.about, "threshold": m.threshold,
         "scores": m.info.get("scores"), "test": m.info.get("test")} for m in MODELS.values()]}


def chosen(model: str = DEFAULT) -> RiskModel:
    """Reads ?model=... in the address."""
    if model not in MODELS:
        raise HTTPException(404, "Unknown model. Choose one of: " + ", ".join(MODELS))
    return MODELS[model]


# ---------- why this score? ----------
AGES = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59",
        "60–64", "65–69", "70–74", "75–79", "80 or older"]


def yes_no(label):
    return lambda v: f"{label}: {'yes' if v else 'no'}"


# column: (reference answer, how to write an answer)
# Sex, race, marital status, education, income and insurance are not listed:
# there is no meaningful "reference" answer for them.
FACTORS = {
    "BMI": (22, lambda v: f"BMI {v:.1f}"),
    "AgeGroup": (8, lambda v: f"Age {AGES[v - 1]}"),
    "GenHealth": (2, lambda v: "General health: " + ["excellent", "very good", "good", "fair", "poor"][v - 1]),
    "PhysHealthDays": (0, lambda v: f"Days of poor physical health: {v}"),
    "MentHealthDays": (0, lambda v: f"Days of poor mental health: {v}"),
    "HighBP": (0, yes_no("High blood pressure")),
    "HighChol": (0, yes_no("High cholesterol")),
    "CholCheck": (1, lambda v: "Cholesterol check: " + ["within 5 years", "over 5 years ago", "never"][v - 1]),
    "HeartDisease": (0, yes_no("Heart disease")),
    "Stroke": (0, yes_no("Stroke")),
    "KidneyDisease": (0, yes_no("Kidney disease")),
    "COPD": (0, yes_no("COPD")),
    "Asthma": (0, yes_no("Asthma")),
    "Arthritis": (0, yes_no("Arthritis")),
    "Depression": (0, yes_no("Depression")),
    "DiffWalk": (0, yes_no("Difficulty walking")),
    "Smoker": (4, lambda v: "Smoking: " + ["every day", "some days", "former smoker", "never"][v - 1]),
    "PhysActivity": (1, yes_no("Exercise in the past month")),
    "HeavyDrinker": (0, yes_no("Heavy drinking")),
    "Fruits": (1, yes_no("Fruit every day")),
    "Veggies": (1, yes_no("Vegetables every day")),
}


def explain(risk_model, answers):
    """Change one answer at a time to its reference and see how the score moves.
    Returns (score, reasons). "points" > 0 means the answer raises the score."""
    changed = [name for name, (ref, _) in FACTORS.items()
               if answers[name] is not None and answers[name] != ref]
    rows = [answers] + [{**answers, name: FACTORS[name][0]} for name in changed]
    scores = risk_model.scores(pd.DataFrame(rows))

    reasons = []
    for name, other in zip(changed, scores[1:]):
        points = round(float(scores[0] - other) * 100)
        if points:
            ref, text = FACTORS[name]
            reasons.append({"answer": text(answers[name]), "reference": text(ref), "points": points})
    reasons.sort(key=lambda r: -abs(r["points"]))
    return float(scores[0]), reasons[:6]


@app.post("/predict")
def predict(person: Person, risk_model: RiskModel = Depends(chosen)):
    score, reasons = explain(risk_model, person.model_dump())
    return {"model": risk_model.key, "score": round(score, 3),
            "at_risk": score >= risk_model.threshold, "reasons": reasons}


# ---------- CSV files ----------
COLUMNS = list(Person.model_fields)
MAX_BYTES = 5_000_000


def allowed_values(column):
    """Text such as "1 to 5", read from the rules of the Person class."""
    rule = Person.model_json_schema()["properties"][column]
    rule = rule.get("anyOf", [rule])[0]
    if "enum" in rule:
        *first, last = map(str, rule["enum"])
        return f'{", ".join(first)} or {last}'
    return f'{rule["minimum"]} to {rule["maximum"]}'


def check_row(raw, decimal_comma):
    """Turn one CSV row (text) into numbers. Empty cells mean "don't know".
    A wrong value is left out (treated like "don't know") and reported.
    Returns (good values, {column: wrong text})."""
    values, wrong = {}, {}
    for name in COLUMNS:
        text = (raw.get(name) or "").strip()
        if text == "" or text.lower() == "nan":
            continue
        try:
            number = float(text.replace(",", ".") if decimal_comma else text)
            values[name] = int(number) if number.is_integer() else number
        except ValueError:
            wrong[name] = text
    try:
        Person.model_validate(values)          # same range checks as the form
    except ValidationError as e:
        # empty cells are allowed in a file, so ignore "missing" errors
        for error in e.errors():
            name = error["loc"][0]
            if error["type"] != "missing" and name in values:
                wrong[name] = str(values.pop(name))
    return values, wrong


# (label, column, test): used for "common risk factors"
COMMON = [
    ("High blood pressure", "HighBP", lambda v: v == 1),
    ("High cholesterol", "HighChol", lambda v: v == 1),
    ("Obesity (BMI 30 or more)", "BMI", lambda v: v >= 30),
    ("Fair or poor general health", "GenHealth", lambda v: v >= 4),
    ("Age 60 or older", "AgeGroup", lambda v: v >= 9),
    ("Difficulty walking", "DiffWalk", lambda v: v == 1),
    ("Heart disease", "HeartDisease", lambda v: v == 1),
    ("No exercise in the past month", "PhysActivity", lambda v: v == 0),
]


def common_factors(rows, survey):
    """Share of the rows that have each risk factor, among the rows that answered."""
    found = []
    for label, column, has in COMMON:
        answers = [values[column] for values in rows if column in values]
        if answers:
            found.append({"label": label, "value": sum(map(has, answers)) / len(answers),
                          "n": len(answers), "survey": survey.get(label)})
    return sorted(found, key=lambda f: -f["value"])


def test_first(risk_model, checked, results, limit=10):
    """The people at risk with the highest scores, with what raises their score most."""
    at_risk = [i for i, r in enumerate(results) if r["at_risk"] == 1]
    people = []
    for i in sorted(at_risk, key=lambda i: -results[i]["score"])[:limit]:
        _, reasons = explain(risk_model, {c: checked[i][0].get(c) for c in COLUMNS})
        people.append({"row": results[i]["row"], "score": results[i]["score"],
                       "ignored": results[i]["ignored"],
                       "reasons": [r["answer"] for r in reasons if r["points"] > 0][:3]})
    return people


@app.get("/template.csv")
def template():
    example = dict.fromkeys(COLUMNS, 0)
    example.update(BMI=27.5, GenHealth=3, AgeGroup=7, CholCheck=1, Smoker=4, PhysActivity=1,
                   Fruits=1, Veggies=1, Education=4, Income=5, Race=1, Marital=1, HealthPlan=1)
    text = ",".join(COLUMNS) + "\n" + ",".join(str(example[c]) for c in COLUMNS) + "\n"
    return Response(text, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=template.csv"})


@app.post("/predict_csv")
def predict_csv(file: UploadFile, risk_model: RiskModel = Depends(chosen)):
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
    results = [{"row": i + 1, "score": None, "at_risk": None,
                "ignored": ", ".join(f"{k} = {v}" for k, v in wrong.items()),
                "age": values.get("AgeGroup"), "bmi": values.get("BMI")}   # for the charts
               for i, (values, wrong) in enumerate(checked)]
    good = [i for i, (values, _) in enumerate(checked) if values]   # skip rows with nothing usable
    if good:
        table = pd.DataFrame([checked[i][0] for i in good])
        for i, score in zip(good, risk_model.scores(table.reindex(columns=COLUMNS))):
            results[i].update(score=round(float(score), 3), at_risk=int(score >= risk_model.threshold))

    # how many rows have a wrong value in each column
    # and which wrong values they are: {column: {value: times}}
    problems = []
    for c in COLUMNS:
        found = Counter(wrong[c] for _, wrong in checked if c in wrong)
        if found:
            problems.append({"column": c, "rows": sum(found.values()), "allowed": allowed_values(c),
                             "values": found.most_common(10),            # the 10 most frequent
                             "others": sum(n for _, n in found.most_common()[10:])})
    return {"model": risk_model.key, "total": len(rows), "scored": len(good),
            "at_risk": sum(r["at_risk"] == 1 for r in results),
            "flagged": sum(bool(r["ignored"]) for r in results),
            "problems": problems, "results": results,
            "testFirst": test_first(risk_model, checked, results),
            "common": common_factors([checked[i][0] for i in good], risk_model.info.get("common", {}))}
