# Diabetes risk demo app

A FastAPI app with two models. Choose one at the top of the page; it is used for one person, for CSV files and in the "Model & data" tab.

| Model | File | Test recall | Test ROC-AUC |
|---|---|---:|---:|
| BRFSS 2015 (default) | `BRFSS_2015/diabetes_model.joblib` | 0.802 | 0.835 |
| BRFSS 2011–2015 (merged) | `HOFSA/diabetes_model_2011_2015.joblib` | 0.802 | 0.831 |

Each model is tested on its own test set, so the two lines do not compare the same people.

The models are listed in `models.py`. In the API, add `?model=2015` or `?model=2011-2015` to `/predict` and `/predict_csv`; `/models` gives the list. A new model must use the same 28 columns as the form.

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

Shows the test scores, confusion matrix, ROC curve, feature importance and a summary of the data. The numbers are in `static/model_info/`, one file per model. After changing a model or its data, rebuild them with `python build_model_info.py` (needs the clean CSV files).

## Why this score?

For one person, the app changes one answer at a time to a reference answer (for example BMI 22) and shows how many points the score moves. It explains the model, not the causes of diabetes.

## CSV files

The page can score a whole CSV file (up to 5 MB). Download the template from the page to get the column names. Empty cells mean "don't know", and extra columns are ignored. The results include charts: a summary, the spread of the scores, and the share at risk by age and BMI. A wrong value (for example `Income = 8`) is treated like "don't know" and listed next to its row. A table counts each wrong value per column. The results can be sorted by file order, score or wrong values, and the download follows the chosen order. The page also lists who to test first (highest scores, with reasons) and the most common risk factors compared with the survey. The table is split into pages (10, 25, 50 or 100 rows); the download always has all rows.

The score is for ranking risk. It is not a probability and not a medical diagnosis.
