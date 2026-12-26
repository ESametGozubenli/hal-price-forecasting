[**Türkçe**](README_TR.md)

# HAL Price Forecasting & Decision Support System

A three-person machine learning course project for wholesale produce purchasing, inventory and cost planning. The system estimates minimum and maximum prices in TL/kg, predicts price direction with separate classifiers, and provides a historical price-behavior profile where the product series has sufficient data.

- **Forecasting.** Six global regressors use direct multi-step targets for seven daily prices, four weekly averages and six monthly averages.
- **Direction.** Three independent classifiers predict falling, flat or rising prices. The seven-day task produces one label, and weekly and monthly tasks produce one label per horizon.
- **Product behavior.** The fixed historical K-Means catalogue covers 90 of 231 series.
- **Serving.** FastAPI exposes price, direction and catalogue outputs through a shared inference engine and SQLite cache. A scheduled collector validates candidate snapshots before activation.

## Data and ML workflow

The main HAL archive covers 2016-01-04 to 2026-10-26 (307,481 cleaned observations). The separately validated inference snapshot contains 309,567 HAL observations. İBB supplies market prices and TCMB supplies currency selling rates. E-FX adds USD/EUR to three final regressors. Diesel, CPI and agricultural input prices were explored in research arms. Raw data access and redistribution are governed by the respective sources. [Data and access](docs/DATASET.md)

Features include lags, rolling statistics, cyclical calendar values, midpoint and spreads, historical changes, observation counts, coverage and age. Three expanding chronological folds and separate main validation controlled model selection. Historical scores are retrospective. Preprocessing is fit within the training period. V1 compared Linear Regression, XGBoost, LightGBM and CatBoost. V2/V3 explored log and relative-log targets, residuals, MAE loss, time weighting and Optuna.

## Selected results

| Price task | Final algorithm / inputs | MAE TL/kg | RMSE TL/kg | R² |
|---|---|---:|---:|---:|
| Daily min | LightGBM / E0 | 13.30 | 48.69 | .951 |
| Daily max | LightGBM / E-FX | 15.03 | 55.48 | .957 |
| Weekly min | LightGBM / E0 | 16.80 | 57.47 | .891 |
| Weekly max | LightGBM / E0 | 19.64 | 66.61 | .907 |
| Monthly min | LightGBM / E-FX | 36.70 | 136.43 | .239 |
| Monthly max | CatBoost / E-FX | 29.26 | 72.77 | .788 |

Each row uses that model’s historical eligible set. On shared samples the monthly maximum model’s primary error was 26.469 TL/kg versus 29.895 for Naive and 31.417 for Seasonal Naive. Naive led on four tasks. MAE measures average absolute error, RMSE gives larger errors more weight, and macro error balances product-series or horizon contributions according to the evaluation protocol.

| Direction task | Final classifier | Historical Macro F1 | Dummy |
|---|---|---:|---:|
| Seven-day direction | CatBoost E0 | .4946 | .1504 |
| Weekly direction | CatBoost V2 | .4362 | .1178 |
| Monthly direction | Logistic Regression E0 | .4591 | .2025 |

Labels use observed midpoint changes of ±3% for short and weekly horizons and ±5% for monthly. Logistic Regression, XGBoost, LightGBM and CatBoost were benchmarked. V2 explored class, soft and decision weights, CatBoost tuning, convergence, ensembles and monthly E-FX. Historical Macro F1 fell relative to main validation.

K-Means covers 35 more volatile and 55 comparatively stable series. DBSCAN, Gaussian mixtures and agglomerative clustering were evaluated with Silhouette, Davies–Bouldin, Calinski–Harabasz and between-window ARI. Size balance, interpretation and stability supported K-Means. PCA was used for visualization. [Evaluation details and scope](docs/MODEL_RESULTS.md)

## Architecture and setup

[Architecture and update pipeline](docs/ARCHITECTURE.md) · [API routes](docs/API.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

Python 3.12, pandas, NumPy, scikit-learn, LightGBM, CatBoost, XGBoost, Optuna, Joblib, FastAPI, PyArrow and SQLite. Frontend stack, run commands and screenshots are pending the source handoff.

~~~powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-backend.txt
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open /docs for Swagger or /openapi.json for the contract. Forecasts require the separately provisioned trusted runtime assets in [the model catalogue](models/README.md). Scheduler replay and snapshot rollback were tested. Permanent scheduling and activation on the first new live publication await operational verification.

## Team and use

- **Ebubekir Samet Gözübenli** worked on experiment design, model development and evaluation, shared inference, backend integration and automated updates. [GitHub profile](https://github.com/ESametGozubenli)
- **Burak** prepared common datasets and features and carried out the clustering work.
- **Resul** prepared direction-classification data and developed the frontend.

Code license selection is pending. Source data, model packages and code have separate sharing conditions. [Data and access](docs/DATASET.md)
