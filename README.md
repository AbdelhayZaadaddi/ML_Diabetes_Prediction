# Diabetes Prediction — BRFSS 2015

A machine learning **classification** project that predicts whether a person has diabetes from their health indicators, lifestyle habits and demographic information.

## Project goal

Diabetes is one of the most common chronic diseases in the United States, and many people who have it don't know it. The aim of this project is to build a model that tells, from a set of answers to a health survey, whether a respondent is likely to be **diabetic**, **pre-diabetic** or **healthy**. This kind of model can help with early screening. Because pre-diabetes turned out to be too rare to predict reliably, the [final model](#modelling-and-results) groups it with diabetes as **at risk**.

## Dataset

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

### Limitations

- The answers are self-reported in a telephone survey, so they can be wrong or incomplete.
- The data covers one survey year (2015) in the United States.
- The survey weights are not used, so the results do not describe the whole U.S. population.
- Feature importance shows what the model uses, not what causes diabetes.
- This is a student project for screening research, **not a medical diagnosis tool**.

## Getting the data

Download the 2015 BRFSS data from the [CDC website](https://www.cdc.gov/brfss/annual_data/annual_2015.html) and save it as `2015.csv` in the `BRFSS_2015/` folder. The file is excluded from Git by [.gitignore](.gitignore).
