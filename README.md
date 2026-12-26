# Diabetes Prediction — BRFSS 2011–2015

A machine learning **classification** project that predicts whether a person has diabetes from their health indicators, lifestyle habits and demographic information.

## Project goal

Diabetes is one of the most common chronic diseases in the United States, and many people who have it don't know it. The aim of this project is to build a model that tells, from a set of answers to a health survey, whether a respondent is likely to be **diabetic**, **pre-diabetic** or **healthy**. This kind of model can help with early screening. Because pre-diabetes turned out to be too rare to predict reliably, the [final model](#modelling-and-results) groups it with diabetes as **at risk**.

The project has three main parts:

1. **[BRFSS 2015](#dataset):** the full study of one survey year, from exploration to the final model.
2. **[Merged 2011–2015 data](#merged-model-brfss-20112015):** the same work on five survey years, in [HOFSA/](HOFSA/).
3. **[Demo app](#demo-app):** a web page to try both models, in [App/](App/).

## Repository structure

| Folder | Content |
|---|---|
| [BRFSS_2015/](BRFSS_2015/) | 2015 data preparation, exploration and modelling |
| [HOFSA/](HOFSA/) | Merge of the five years, exploration and modelling |
| [App/](App/) | FastAPI demo app |
| [BRFSS_2011/](BRFSS_2011/), [BRFSS_2012/](BRFSS_2012/), [BRFSS_2013/](BRFSS_2013/), [BRFSS_2014/](BRFSS_2014/) | Separate work on each of the other years |
| [docs/](docs/) | The 2015 exploration explained block by block (HTML) |

## Dataset

This section and the next two describe the 2015 study.

The data comes from the **Behavioral Risk Factor Surveillance System (BRFSS) 2015**, a yearly telephone survey run by the U.S. Centers for Disease Control and Prevention (CDC).

- **Source:** [CDC — BRFSS 2015 annual data](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- **Size:** 441,456 respondents × 330 variables (about 500 MB, not included in this repository)
- **Coverage:** 53 U.S. states and territories, interviews from January 2015 to March 2016
- **Format:** one row per respondent. Answers are stored as numeric codes (see the codebook)

### Target variable: `DIABETE3`

| Code | Meaning | Respondents | Share |
|---|---|---:|---:|
| 3 | No diabetes | 372,104 | 84.3% |
| 1 | Diabetes | 57,256 | 13.0% |
| 4 | Pre-diabetes / borderline | 7,690 | 1.7% |
| 2 | Diabetes only during pregnancy | 3,608 | 0.8% |
| 7 / 9 / empty | Don't know / refused / missing | 798 | 0.2% |

The classes are **strongly imbalanced**, so this needs to be handled during modelling.

### Key features

| Column | Meaning |
|---|---|
| `_BMI5` | Body mass index (× 100) |
| `GENHLTH` | General health (1 = Excellent … 5 = Poor) |
| `PHYSHLTH` / `MENTHLTH` | Days of poor physical / mental health in the past 30 days |
| `_RFHYPE5` | High blood pressure |
| `CVDINFR4` | Heart attack ever |
| `_SMOKER3` | Smoking status |
| `EXERANY2` | Any exercise in the past month |
| `_AGEG5YR` | Age in 5-year groups |
| `SEX` | Sex |
| `_EDUCAG`, `_INCOMG` | Education level, income group |

## Exploratory data analysis

The full analysis is in [EDA_BRFSS_2015.ipynb](BRFSS_2015/EDA_BRFSS_2015.ipynb). Main findings:

**Distribution of key categorical variables**, including the diabetes target:

![Categorical variables](BRFSS_2015/images/categorical_variables.png)

**BMI is higher for diabetic respondents**, and high blood pressure increases steadily with age:

![BMI by diabetes status and high blood pressure by age](BRFSS_2015/images/bmi_diabetes_bp.png)

**Correlations between health indicators:**

![Correlation heatmap](BRFSS_2015/images/correlation_heatmap.png)

**The survey leans toward older adults:**

![Age distribution](BRFSS_2015/images/age_distribution.png)

### Data quality notes

- **About 45% of cells are empty.** Many questions come from optional modules, and 102 columns are more than 90% empty, so only a relevant subset of columns will be kept.
- **Special codes** such as `7`/`77` (don't know), `9`/`99` (refused) and `88` (none) must be recoded before modelling.
- **No duplicate rows.**
- Several columns are duplicates of each other (raw answer and derived version, e.g. `EDUCA` ↔ `_EDUCAG`), so only one of each is kept.

## Modelling and results

The modelling is done step by step in the `modeling_2015_step_*.ipynb` notebooks in [BRFSS_2015/](BRFSS_2015/). The data is split 80% train / 20% test (stratified). Every choice is made with 5-fold cross-validation on the training set, and the test set is used only for the final evaluation.

### Models compared (3 classes, balanced class weights)

| Model | Macro F1 | Macro recall | ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 0.428 | 0.529 | 0.785 |
| Logistic Regression | 0.427 | 0.531 | 0.786 |
| HistGradientBoosting | 0.422 | 0.534 | 0.785 |
| Decision Tree | 0.407 | 0.513 | 0.755 |
| Baseline (always "No") | 0.307 | 0.333 | 0.500 |

### Class imbalance (HistGradientBoosting)

| Method | Macro F1 | Diabetes recall | Pre-diabetes recall |
|---|---:|---:|---:|
| SMOTE | 0.423 | 0.27 | 0.00 |
| **Class weights (chosen)** | 0.422 | 0.64 | 0.33 |
| Undersampling | 0.413 | 0.59 | 0.37 |
| None | 0.404 | 0.19 | 0.00 |

Tuning changed very little (macro F1 0.422 to 0.424). Best settings: `learning_rate=0.03`, `max_leaf_nodes=63`, `min_samples_leaf=100`, `l2_regularization=1.0`.

### Final model: 2 classes

Pre-diabetes (1.7% of respondents) could not be predicted reliably (precision about 0.03), so the final model predicts **"No diabetes"** or **"At risk"** (pre-diabetes or diabetes).

| Score | Cross-validation | Test |
|---|---:|---:|
| Recall | 0.803 | 0.802 |
| Precision | 0.324 | 0.323 |
| F1 | 0.462 | 0.461 |
| ROC-AUC | 0.834 | 0.835 |
| Accuracy | 0.724 | 0.724 |

The model finds about **80% of the people at risk**, but only about **1 in 3** of the people it flags is really at risk. Accuracy is lower than that of a model that always says "No" (about 85%), which finds nobody.

![Confusion matrix on the test set](BRFSS_2015/images/confusion_matrix.png)

![ROC curve on the test set](BRFSS_2015/images/roc_curve.png)

### Most important features

General health, age, BMI, high blood pressure and high cholesterol matter most.

![Permutation importance](BRFSS_2015/images/feature_importance.png)

## Merged model: BRFSS 2011–2015

The notebooks in [HOFSA/](HOFSA/) clean the five survey years with the same rules as 2015, put them together and train a second 2-class model. Run them in this order:

| # | Notebook | Content |
|---|---|---|
| 1 | [merge_2011_2015](HOFSA/merge_2011_2015.ipynb) | Clean each year and merge them |
| 2 | [EDA_2011_2015](HOFSA/EDA_2011_2015.ipynb) | Exploration, train / test split |
| 3 | [modeling_2011_2015_step_1](HOFSA/modeling_2011_2015_step_1.ipynb) | Compare the models |
| 4 | [modeling_2011_2015_step_2](HOFSA/modeling_2011_2015_step_2.ipynb) | Tune the best model and choose the threshold |
| 5 | [modeling_2011_2015_step_3](HOFSA/modeling_2011_2015_step_3.ipynb) | Final test, save the model |

### Data

- **Size:** 2,374,750 respondents and 28 features, split 80% train / 20% test with the same years and classes in both parts.
- **At risk:** 14.4% of respondents, almost the same every year (14.0% to 14.8%).
- **Questions not asked every year:** six features are empty in some years. For example, blood pressure and cholesterol are missing in 2012 and 2014. The empty cells are kept, because removing these features or filling them gave lower scores.

### Models compared (2 classes, 5-fold cross-validation on 300,000 people)

| Model | ROC-AUC | Recall | F1 |
|---|---:|---:|---:|
| **HistGradientBoosting (chosen)** | 0.828 | 0.786 | 0.452 |
| Random Forest | 0.826 | 0.770 | 0.456 |
| Logistic Regression | 0.821 | 0.760 | 0.452 |
| Decision Tree | 0.811 | 0.779 | 0.435 |
| Baseline (always "No") | 0.500 | 0.000 | 0.000 |

### Final result

The threshold (0.494) was chosen on the training data to find at least 80% of the people at risk.

| Score | Cross-validation | Test |
|---|---:|---:|
| Recall | 0.800 | 0.802 |
| Precision | 0.316 | 0.315 |
| F1 | 0.453 | 0.453 |
| ROC-AUC | 0.832 | 0.831 |
| Accuracy | 0.721 | 0.720 |

- **More data did not help much.** In a quick test on 2015 respondents, training on all five years gave a ROC-AUC of 0.8361, against 0.8357 with 2015 alone.
- **Young people are the main weakness.** The model finds 41% of the people at risk under 45, against 79% at 45–64 and 87% at 65 and over.
- The final scores of the 2015 and merged models come from different test sets, so they should not be compared directly.

## Demo app

The [App/](App/) folder contains a FastAPI app with one web page. You can choose the 2015 model (default) or the merged model, then:

- **score one person** from a form, and see which answers move the score most;
- **score a CSV file**, with charts and a list of who to test first;
- **look at the model and its data:** test scores, confusion matrix, ROC curve and feature importance.

Both trained models are in the repository, so the app runs without downloading the BRFSS data. With Python 3.11 or newer:

```bash
cd App
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000. More details are in the [app README](App/README.md).

## Limitations

- The answers are self-reported in a telephone survey, so they can be wrong or incomplete.
- The data covers only the United States, from 2011 to 2015.
- The survey weights are not used, so the results do not describe the whole U.S. population.
- Feature importance shows what the model uses, not what causes diabetes.
- This is a student project for screening research, **not a medical diagnosis tool**.

## Getting the data

The raw files are not in the repository. They are excluded from Git by [.gitignore](.gitignore).

- **2015 study:** download the data from the [CDC website](https://www.cdc.gov/brfss/annual_data/annual_2015.html) and save it as `BRFSS_2015/2015.csv`.
- **Merged data:** also save the other years as `Dataset/2011.csv`, `Dataset/2012.csv`, `Dataset/2013.csv` and `Dataset/2014.csv` (they are available as CSV files on [Kaggle](https://www.kaggle.com/datasets/cdc/behavioral-risk-factor-surveillance-system/data)). The merge notebook also compares its result with `BRFSS_2012/diabetes_clean_2012.csv` and `BRFSS_2015/diabetes_clean_2015.csv`, so run the 2012 and 2015 data preparation notebooks first.
