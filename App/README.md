# Diabetes risk demo app

A FastAPI app that uses the final model (`BRFSS_2015/diabetes_model.joblib`).

## Run it

From the `App/` folder, with Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000 (API documentation: http://127.0.0.1:8000/docs).

## Model and data tab

Shows the test scores, confusion matrix, ROC curve, feature importance and a summary of the data. The numbers are in `static/model_info.json`; after changing the model or the data, rebuild it with `python build_model_info.py`.

## Why this score?

For one person, the app changes one answer at a time to a reference answer (for example BMI 22) and shows how many points the score moves. It explains the model, not the causes of diabetes.

## CSV files

The page can score a whole CSV file (up to 5 MB). Download the template from the page to get the column names. Empty cells mean "don't know", and extra columns are ignored. The results include charts: a summary, the spread of the scores, and the share at risk by age and BMI. A wrong value (for example `Income = 8`) is treated like "don't know" and listed next to its row. A table counts each wrong value per column. The results can be sorted by file order, score or wrong values, and the download follows the chosen order. The page also lists who to test first (highest scores, with reasons) and the most common risk factors compared with the survey. The table is split into pages (10, 25, 50 or 100 rows); the download always has all rows.

The score is for ranking risk. It is not a probability and not a medical diagnosis.
