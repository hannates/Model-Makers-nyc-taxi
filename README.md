IEOR 4525: Machine Learning for Financial Engineering & OR group project. We predict the number of pickups in each of New York City's taxi zones during the next hour as y=log(1+pickups), for yellow taxis, green taxis, and high-volume-for-hire vehicles. Five models of increasing complexity are compared: historical mean, linear regression, lasso, random forest, and XGBoost.

Results:
The random forest has the lowest MAE for every service, and XGBoost has the lowest RMSE for yellow taxis. The strongest predictor in every model is the average of the same hour over the previous four weeks. Adding other services' data did not improve accuracy. Full results are in the report.

Repository structure:
| Path | What it contains |
|---|---|
| `data/processed/` | Cleaned zone-hour data, weather and zone neighbours (see `data/processed/README.md`) |
| `data/reference/` | Taxi zone lookup table and zone shapefile |
| `notebooks/data_cleaning.ipynb` | Raw TLC trips → hourly zone-level files, weather, neighbouring zones |
| `notebooks/02_features_cv.ipynb` | Builds the feature tables and shows the cross-validation folds |
| `notebooks/03_linear_lasso.ipynb` | Linear regression and Lasso (effect of alpha) |
| `notebooks/04_random_forest.ipynb` | Random forest: tuning, zero cutoff, error breakdowns, training-data size |
| `notebooks/BASELINE_NOTEBOOK_NAME.ipynb` | Historical mean baseline |
| `notebooks/XGBOOST_NOTEBOOK_NAME.ipynb` | XGBoost: hyperparameters, results, cross-service test |
| `src/features.py` | Builds all features (only uses information from before the predicted hour) |
| `src/cv.py` | Shared time-series cross-validation folds and 2023/2024 test split |

Data
Trips: NYC TLC trip records, December 2022 to December 2024 (75 monthly Parquet files), from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page. The raw files are not in the repo because of their size. To rerun the cleaning, download them into data/raw/.
Weather: hourly temperature, precipitation, and wind speed from the Open-Meteo archive (one point for the whole city).
Zones: TLC taxi zone lookup table and shapefile, in data/reference/.

How to run
Install the packages:
pip install pandas numpy pyarrow scikit-learn xgboost matplotlib geopandas requests psutil
Run the notebooks from inside the notebooks/ folder, in this order:
1. data_cleaning.ipynb: only needed if you want to rebuild data/processed/ from the raw files. The cleaned files are already in the repo.
2. 02_features_cv.ipynb: builds the feature tables in data/features/. They are not in the repo (too large), so run this before any model notebook.
3. The model notebooks, in any order.
