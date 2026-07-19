# 🚛 APS Failure Diagnosis — Datadive GDGoC '26

Binary classification of Scania truck failures: predicting whether a failure originated from the **Air Pressure System (APS)** or another subsystem, to reduce manual diagnostic time at service centers.

## Problem
Every truck in this dataset has already failed — the task is determining *which* system caused it. The dataset is heavily imbalanced (~1.67% APS failures in training data), and errors are cost-asymmetric: missing a real APS failure (FN) costs **50x** more than a false alarm (FP).

**Cost Formula:** `Total Cost = 10 × FP + 500 × FN`

## 🔗 Live App
**[APS Failure Diagnosis Tool](https://datadive-gdgoc26---scania-truck-aps-classification.streamlit.app/)**

Upload a truck sensor CSV to get APS-failure predictions at the cost-optimized threshold.

## Contents
- `datadive_notebook.ipynb` — full EDA, feature engineering, modelling, and threshold justification
- `app.py` — Streamlit app source
- `xgb_model.json` — trained XGBoost model
- `APSFailureDiagnosis_Summary_DatadiveGDGoC26.pdf` — 1-page summary
- `aps_failure_training_set.csv` / `aps_failure_test_set.csv` — source data
- `DataDive_instructions.pdf` — original competition brief

## Key Insights
- **Missingness is informative, not just noise.** A cluster of sensor columns (`br_000`, `bq_000`, `bp_000`...) is missing in ~80% of non-APS trucks but only ~8% of APS-failure trucks — whether these sensors reported at all is itself predictive, so we encoded presence/absence as explicit features rather than only imputing values.
- **One dominant signal drives most predictions.** Feature `ck_000` contributes ~47% of model importance, suggesting the model relies heavily on this (anonymized) sensor. If its measurements become unreliable or unavailable, prediction quality may degrade.
- **Linear correlation analysis failed to identify the model's most influential feature** (`ck_000`), showing that its predictive value arises from nonlinear feature interactions rather than simple univariate relationships.
- **Threshold choice mattered as much as model choice.** Threshold optimization (0.22 vs. 0.5) reduced total cost by ~33% and recovered 16 additional APS failures without changing the underlying model.

## Final Metrics (Test Set, n=16,000)
| Threshold | Precision | Recall | FP | FN | Cost |
|---|---|---|---|---|---|
| Default 0.5 | 0.644 | 0.915 | 190 | 32 | 17,900 |
| **Chosen (0.22)** | 0.478 | **0.957** | 392 | **16** | **11,920** |
| Naive "always neg" baseline | — | 0 | 0 | 375 | 187,500 |

XGBoost consistently outperformed Logistic Regression across all evaluation metrics and business cost, making it the final model. Moderate overfitting was observed (train PR-AUC 0.985 vs. validation 0.875), but validation performance remained strong.

## Threshold Rationale
Threshold was optimized on a validation set by sweeping 0.01–0.99 and minimizing business cost (`10×FP + 500×FN`), rather than using the default 0.5 or maximizing F1. The selected threshold (**0.22**) increased recall from 91.5% to 95.7%, reducing total cost by **33.4%** versus the default threshold and **93.6%** versus no model.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
