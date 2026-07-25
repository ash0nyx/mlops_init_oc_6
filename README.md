# Credit Scoring MLOps

Credit scoring model for "Prêt à dépenser", a consumer finance company. The model
predicts the probability that a client defaults, then classifies a loan application
as granted or refused.

Built for the OpenClassrooms "Initiez-vous au MLOps" project (Option B) on the
Home Credit Default Risk dataset.

[Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk/overview)

## Objectives

- Build and optimize a binary classification model for credit default risk.
- Explain predictions globally and per client (feature importance, SHAP).
- Run an end-to-end MLOps workflow with MLflow (tracking, model registry, serving).

## Business constraints

- Class imbalance: about 8 percent of clients default.
- Asymmetric error cost: a false negative (a bad client accepted) costs about ten
  times a false positive (a good client refused).
- The decision threshold is optimized on business cost, not left at 0.5.

## Plan

- [x] Step 0. Project setup (uv, git, folder structure)
- [x] Step 1. Prepare, clean and enrich the data
- [ ] Step 2. Track experiments with MLflow
- [ ] Step 3. Model with several algorithms and cross-validation
- [ ] Step 4. Optimize hyperparameters and the business threshold

## Current status

Setup done. Starting Step 1: adapting a Kaggle feature-engineering kernel to build
the feature matrix.

## Project structure

```
data/
  bronze/      raw CSVs (not tracked in git)
  silver/      cleaned and joined tables
  gold/        final feature matrix, ready to train
notebooks/     EDA, modeling and optimization notebooks
src/           reusable code (feature pipeline, business metric)
reports/
  figures/     saved plots and MLflow screenshots
```

## Stack

Python 3.12, uv, pandas, scikit-learn, LightGBM, XGBoost, MLflow, Optuna, SHAP.

## Data

Home Credit Default Risk dataset (7 tables joined on client and credit ids). The data
is not tracked in git. Place the CSV files in `data/bronze/`.

## Credits

Feature engineering adapted from public Kaggle notebooks:

- Will Koehrsen, ["Start Here: A Gentle Introduction"](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction) (exploratory analysis)
- Aguiar, ["LightGBM with Simple Features"](https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features) (feature engineering)
