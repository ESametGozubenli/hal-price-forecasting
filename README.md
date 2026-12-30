[**Türkçe**](README_TR.md)

# HAL Price Forecasting & Decision Support System

## Academic revision · Completed development CV

**180/180 regression folds are complete** across 10 algorithms, six min/max resolution tasks and three expanding time windows. Each resolution has 60 completed folds. Weekly results use 24 verified archive folds and 36 new fits. This branch contains development CV results. Revised model selection, main validation and retrospective scoring remain pending. The verified application release remains on [main](https://github.com/ESametGozubenli/hal-price-forecasting/tree/main).

| Model family | E0 candidates |
|---|---|
| Linear and margin-based | Linear Regression, Ridge Regression, LinearSVR |
| Bagged and randomized trees | Random Forest, Extra Trees |
| Gradient boosting | XGBoost, LightGBM, CatBoost |
| Neural networks | PyTorch MLP and LSTM |

Classification revisions are pending and clustering feature/revision work is coordinated by Burak. The historical results below describe the previously verified application models.

[Development CV results and charts](academic_revision/README.md) · [180 aggregate fold records](reports/academic_revision/e0_cv_folds.csv)


A three-person machine learning course project for wholesale produce purchasing, inventory and cost planning. The system estimates minimum and maximum prices in TL/kg, predicts price direction with separate classifiers, and provides a historical price-behavior profile where the product series has sufficient data.

- **Forecasting.** Six global regressors use direct multi-step targets for seven daily prices, four weekly averages and six monthly averages.
- **Direction.** Three independent classifiers predict falling, flat or rising prices. The seven-day task produces one label, and weekly and monthly tasks produce one label per horizon.
- **Product behavior.** The fixed historical K-Means catalogue covers 90 of 231 series.
- **Serving.** FastAPI exposes price, direction and catalogue outputs through a shared inference engine and SQLite cache. A scheduled collector validates candidate snapshots before activation.

## Project Overview

The project supports purchase timing, inventory planning and cost analysis for wholesale vegetables and fruit. Estimated midpoint is the average of the corrected minimum and maximum predictions.

## Data Engineering and ML Methodology

The main HAL archive covers 2016-01-04 to 2026-10-26 (307,481 cleaned observations). The separately validated inference snapshot contains 309,567 HAL observations. İBB supplies market prices and TCMB supplies currency selling rates. E-FX adds USD/EUR to three final regressors. Diesel, CPI and agricultural input prices were explored in research arms. Raw data access and redistribution are governed by the respective sources. [Data and access](docs/DATASET.md)

Features include lags, rolling statistics, cyclical calendar values, midpoint and spreads, historical changes, observation counts, coverage and age. Three expanding chronological folds and separate main validation controlled model selection. Historical scores are retrospective. Preprocessing is fit within the training period. V1 compared Linear Regression, XGBoost, LightGBM and CatBoost. V2/V3 explored log and relative-log targets, residuals, MAE loss, time weighting and Optuna.

## Experimental Design

| Track | Purpose |
|---|---|
| E0 / E-FX | Price and calendar features / added USD and EUR |
| E3 / E-COST | Conditional diesel contribution / CPI and agricultural input-cost changes |
| E-ALL | Monthly-minimum combined FX and cost experiment. The development gate was not met. |
| V1 / V2 / V3 | Initial regression comparison / monthly transformations and time weighting / residual and candidate-system development |
| Academic revision | Ten regression algorithms and 180/180 expanding-window CV folds. Model selection, main validation and retrospective evaluation remain pending. |

E3 and E-COST have incomplete historical first-publication and revision evidence. Their results describe the stated availability assumptions. See the [academic-revision branch](https://github.com/ESametGozubenli/hal-price-forecasting/tree/academic-revision) for development code and aggregate CV results.

## Performance · Verified application release

| Price task | Final algorithm / inputs | MAE TL/kg | RMSE TL/kg | R² | Macro MAE |
|---|---|---:|---:|---:|---:|
| Daily min | LightGBM / E0 | 13.30 | 48.69 | .951 | 16.36 |
| Daily max | LightGBM / E-FX | 15.03 | 55.48 | .957 | 18.99 |
| Weekly min | LightGBM / E0 | 16.80 | 57.47 | .891 | 19.61 |
| Weekly max | LightGBM / E0 | 19.64 | 66.61 | .907 | 23.05 |
| Monthly min | LightGBM / E-FX | 36.70 | 136.43 | .239 | 50.15 |
| Monthly max | CatBoost / E-FX | 29.26 | 72.77 | .788 | 39.20 |

Each row uses that model’s historical eligible set. On shared samples the monthly maximum model’s primary error was 26.469 TL/kg versus 29.895 for Naive and 31.417 for Seasonal Naive. Naive led on four tasks. MAE measures average absolute error, RMSE gives larger errors more weight, and macro error balances product-series or horizon contributions according to the evaluation protocol.

| Direction task | Final classifier | Historical Macro F1 | Accuracy | Dummy |
|---|---|---:|---:|---:|
| Seven-day direction | CatBoost E0 | .4946 | .5185 | .1504 |
| Weekly direction | CatBoost V2 | .4362 | .5313 | .1178 |
| Monthly direction | Logistic Regression E0 | .4591 | .5761 | .2025 |

Labels use observed midpoint changes of ±3% for short and weekly horizons and ±5% for monthly. Logistic Regression, XGBoost, LightGBM and CatBoost were benchmarked. V2 explored class, soft and decision weights, CatBoost tuning, convergence, ensembles and monthly E-FX. Historical Macro F1 fell relative to main validation.

K-Means covers 35 more volatile and 55 comparatively stable series. DBSCAN, Gaussian mixtures and agglomerative clustering were evaluated with Silhouette, Davies–Bouldin, Calinski–Harabasz and between-window ARI. Size balance, interpretation and stability supported K-Means. PCA was used for visualization. [Evaluation details and scope](docs/MODEL_RESULTS.md)

## System Architecture

```mermaid
flowchart LR
    S[HAL and FX sources] --> C[Collectors] --> Q[Data validation]
    Q --> P[Preprocessing and features]
    P --> R[Regression]
    P --> D[Direction classifiers]
    P --> K[Historical clustering]
    R --> I[Shared inference]
    D --> I
    K --> I
    I --> SQ[SQLite] --> API[FastAPI] --> F[External frontend]
```

## Technology Stack and Installation

[Architecture and update pipeline](docs/ARCHITECTURE.md) · [API routes](docs/API.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

Python 3.12, pandas, NumPy, scikit-learn, LightGBM, CatBoost, XGBoost, Optuna, Joblib, FastAPI, PyArrow and SQLite. Frontend source is maintained separately. A clone has Python sources and aggregate results. Forecast endpoints and full training require approved data, model and runtime artifacts.

~~~powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-backend.txt
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open /docs for Swagger or /openapi.json for the contract. Forecasts require the separately provisioned trusted runtime assets in [the model catalogue](models/README.md). Scheduler replay and snapshot rollback were tested. Permanent scheduling and activation on the first new live publication await operational verification.

Training entry point: `python -m common.training.cli --help`. See [the reproduction guide](docs/REPRODUCIBILITY.md) and [artifact access](docs/DATASET.md) before launching a run.

```text
app/            FastAPI
automation/     Collection, validation and snapshot activation
common/         Shared data, training and inference
regression/     Price experiments
classification/ Direction experiments
clustering/     Product behavior experiments
configs/        Schemas and recipes
reports/        Aggregate evidence
```

## Team and Contributions

- **Ebubekir Samet Gözübenli** worked on experiment design, model development and evaluation, shared inference, backend integration and automated updates. [GitHub profile](https://github.com/ESametGozubenli)
- **Burak** prepared common datasets and features and carried out the clustering work.
- **Resul** prepared direction-classification data and developed the frontend.

Code license selection is pending. Source data, model packages and code have separate sharing conditions. [Data and access](docs/DATASET.md)


## Limitations and Future Work

- The 2025–2026 historical period had been seen in earlier development. The published historical results are retrospective.
- Monthly minimum has a historical R² of 0.239 and large errors. Weekly price-level R² does not establish price-direction skill.
- Weekly direction Macro F1 decreased from development to historical evaluation. Flat-class recall was 8.64%.
- Rolling cluster ARI was 0.068 across common series. Product coverage depends on the observation history.
- The academic revision completed CV. Revised classification, cluster research, model selection and prospective evaluation remain separate work.
