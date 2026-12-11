# Home Credit default risk: an MLOps pipeline

Group project for the MLOps course at NOVA IMS (spring 2026). It takes the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) problem, predicting whether a loan applicant defaults (`TARGET = 1`), and builds the pipeline around the model rather than chasing the leaderboard: data tests, a leak-free split, tracked experiments, explanations, drift monitoring and an API. The course graded the pipeline, not the score. The final model, a calibrated LightGBM, reaches a ROC-AUC of 0.760 and a PR-AUC of 0.245 on the validation split, where about 8% of applicants default.

This is a fork of the [team repository](https://github.com/marianamelo0/home-credit-mlops) maintained by Mariana Melo, which remains the source of record. This fork adds documentation, CI checks and packaging metadata on top of the team's history. Who did what:

| Block | Member | Work |
|---|---|---|
| A | Mariana Melo | `data_quality` (Great Expectations) and EDA |
| B | Alexandra Varela, Francisca Fernandes | `data_cleaning` and `data_feat_engineering` |
| C | Tiago Antunes | `data_split`, `model_selection` and `model_train` (MLflow, Optuna, SHAP) |
| D | Rui Ferreira | `data_drifts` (PSI, Evidently, alerts) |
| E | Rui Ferreira | `model_predict`, the FastAPI service and the Dockerfile |

The whole team worked on the notebooks (one per block, `notebooks/01`–`05`) and on the report, where each member wrote the section for their own block.

## Pipeline

Built with Kedro 1.4, MLflow 3, LightGBM, FastAPI and Docker; exact versions are pinned in [requirements.txt](requirements.txt). There are eight Kedro pipelines, which run together with `kedro run` or one at a time with `kedro run --pipeline=<name>`:

- `data_quality` runs Great Expectations checks on the raw tables before anything else.
- `data_split` makes a stratified 80/20 split before any cleaning, so nothing is fitted on validation data.
- `data_cleaning` fits the cleaning rules on the training split and applies them to both splits.
- `data_feat_engineering` adds financial ratios, one-hot and target encoding, and RFE feature selection. An optional upload to a Hopsworks feature store is skipped when no API key is set.
- `model_selection` runs GridSearchCV and Optuna (TPE) over five model families, all tracked in MLflow: LightGBM, HistGradientBoosting, random forest, gradient boosting and a WOE logistic-regression scorecard.
- `model_train` fits the selected LightGBM with isotonic calibration, picks a cost-based decision threshold, computes SHAP explanations and registers the model in MLflow.
- `model_predict` scores the validation split in batch.
- `data_drifts` compares training and validation features with per-feature PSI and an Evidently report, and writes an alert payload.

The batch node and the API both score through the same `score_features` function ([model_predict/nodes.py](src/home_credit_mlops/pipelines/model_predict/nodes.py)), so they cannot drift apart.

## Results

Validation metrics for the calibrated LightGBM, from [notebooks/05_drift_and_serving.ipynb](notebooks/05_drift_and_serving.ipynb):

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7600 |
| PR-AUC | 0.2447 |
| Recall at threshold 0.093 | 0.6491 |
| Precision at threshold 0.093 | 0.1751 |
| F1 at threshold 0.093 | 0.2758 |

The threshold was chosen on cost, treating a missed defaulter as more expensive than a false alarm, which is why recall is high and precision low. `EXT_SOURCE_2`, `EXT_SOURCE_3` and the credit-to-income ratio carry the most weight in the SHAP explanations:

![SHAP feature importance](docs/img/shap_top.png)

The drift check marks a run as critical when any feature has a PSI of 0.25 or more, or when more than 30% of features are at 0.10 or more. In the reported run, two target-encoded features, `OCCUPATION_TYPE_TE` and `ORGANIZATION_TYPE_TE`, were above 0.25. [MODEL_CARD.md](MODEL_CARD.md) covers intended use, limitations and fairness.

## Running it

The setup script and commands are for Windows PowerShell. Python 3.12 or newer is required.

```powershell
git clone https://github.com/tiagoslantunes/home-credit-mlops.git
cd home-credit-mlops
.\setup.ps1                        # creates .venv, installs dependencies, checks imports
. .\.venv\Scripts\Activate.ps1
```

Download the eight competition CSVs from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) into `data/01_raw/` (you have to accept the competition rules first; the data is not redistributed here). Then:

```powershell
$env:MPLBACKEND = "Agg"            # keeps the SHAP plots from opening a window
kedro run                          # about 15 minutes from raw CSVs to a calibrated model
kedro viz run                      # optional: pipeline graph at http://localhost:4141
```

### Serving the model

After a run, start the API:

```powershell
uvicorn app.main:app --port 8000   # Swagger UI at http://localhost:8000/docs
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check and summary of loaded artefacts |
| GET | `/model/schema` | The 51 feature names that `/predict` expects |
| POST | `/predict` | Score an already engineered feature vector |
| POST | `/predict/raw` | Score a raw application; the API applies cleaning and feature engineering and reports any fallback features |

The Dockerfile is a multi-stage build on `python:3.12-slim` with a health check. It bundles the trained model, the cleaning artefact and the API:

```powershell
docker build -t home-credit-api .
docker run --rm -p 8000:8000 home-credit-api
```

## Tests

CI ([quality.yml](.github/workflows/quality.yml)) runs the 226 tests that need neither the Kaggle data nor Hopsworks credentials:

```powershell
python -m pytest -q --no-cov tests --ignore=tests/app -k "not TestToFeatureStoreHopsworks"
```

The nine mocked Hopsworks tests run in a separate environment ([requirements-feature-store.txt](requirements-feature-store.txt)), because its dependency pins clash with MLflow's. The API tests in `tests/app/` need the trained artefacts under `data/`, so they only pass after `kedro run`.

## Licence

No open-source licence has been granted; see [LICENSE](LICENSE). The data remains under the Kaggle competition rules. Citation metadata is in [CITATION.cff](CITATION.cff), and the original assignment brief is in [docs/MLOps_project.pdf](docs/MLOps_project.pdf).
