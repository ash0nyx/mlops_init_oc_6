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

Business cost of a single decision:

| True label | Model says | Outcome | Cost |
|---|---|---|---|
| 1 (will default) | 1 (refuse) | Correct: refused a bad client | 0 |
| 0 (will repay) | 0 (accept) | Correct: accepted a good client | 0 |
| 1 (will default) | 0 (accept) | False negative: lost capital | 10 |
| 0 (will repay) | 1 (refuse) | False positive: lost margin | 1 |

Total cost = (10 × false negatives) + (1 × false positives). The model and threshold are
chosen to minimize it.

## Plan

- [x] Step 0. Project setup (uv, git, folder structure)
- [x] Step 1. Prepare, clean and enrich the data
- [x] Step 2. Track experiments with MLflow
- [x] Step 3. Model with several algorithms and cross-validation
- [x] Step 4. Optimize hyperparameters and the business threshold

## Current status

All four steps are done. Chose LightGBM (cross-validated AUC about 0.79) over Logistic
Regression. Defined a business cost (a false negative counts ten times a false positive)
and tuned the decision threshold to 0.48. Hyperparameter search with GridSearchCV and
RandomizedSearchCV confirmed the defaults were already near-optimal, so no gain there.
Explained the model globally and per client with SHAP. The final model is registered in
MLflow as `credit-scoring-lgbm` and was tested through MLflow serving.

AUC (area under the ROC curve) measures how well the model ranks clients by risk: 0.5 is
random, 1.0 is perfect. The shaded area in the plot below is the AUC. About 0.79 means
that, given one real defaulter and one client who repaid, the model gives the defaulter
the higher risk score about 79 percent of the time. In other words, AUC measures how well
the model orders clients by risk, not how many exact decisions it gets right.

In short: it grades the ordering, not the yes/no calls.

![ROC curve of the credit scoring model](reports/figures/roc_curve.png)

Part 1 (this repository) is complete. Part 2 will add deployment and monitoring.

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

The target column is `TARGET` (its original name in `application_train.csv`): 

- **1** means the client defaulted (serious payment difficulty), 
-  **0** means the client repaid. 

About 8 percent of clients are 1. `application_test.csv` has no `TARGET`.

## Setup and usage

Create the environment (needs [uv](https://docs.astral.sh/uv/)):

```
uv sync
```

Build the feature matrix from the raw CSVs in `data/bronze/`. This writes
`data/gold/features.parquet`:

```
uv run python src/features.py           # full run
uv run python src/features.py --debug   # fast run on 10k rows, for testing
```

Explore, model and explain in the notebooks: `01_eda.ipynb`, `02_modeling.ipynb`,
`03_optimization.ipynb`, and `04_explainability.ipynb`.

Start the MLflow UI to view and compare the tracked runs, then open
http://127.0.0.1:5000 in your browser:

```
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Serve the registered model as a REST API on port 5001:

```
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run mlflow models serve -m "models:/credit-scoring-lgbm/1" -p 5001 --env-manager local
```

## Credits

Feature engineering adapted from public Kaggle notebooks:

- Will Koehrsen, ["Start Here: A Gentle Introduction"](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction) (exploratory analysis)
- Aguiar, ["LightGBM with Simple Features"](https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features) (feature engineering)
