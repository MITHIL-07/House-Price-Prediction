# House Price Prediction (Regression Pipeline)

An end-to-end machine learning regression project that predicts house prices from basic property features, built with scikit-learn. The project also includes a data-quality finding: in this dataset, price shows no learnable relationship with the features.

## Dataset
`House_Price_Prediction_Dataset.csv` : 2,000 houses, 10 columns, no missing values, no duplicates.

| Column | Type | Description |
|---|---|---|
| Id | int | Row identifier (dropped) |
| Area | int | Area in sq ft (about 500 to 5000) |
| Bedrooms | int | 1 to 5 |
| Bathrooms | int | 1 to 4 |
| Floors | int | 1 to 3 |
| YearBuilt | int | 1900 to 2023 (converted to HouseAge) |
| Location | category | Downtown, Urban, Suburban, Rural |
| Condition | category | Excellent, Good, Fair, Poor |
| Garage | category | Yes / No |
| **Price** | int | **Target** (about $50k to $1M) |

## Workflow
1. Load and inspect the data (shape, types, missing values, duplicates)
2. Exploratory data analysis (price distribution, correlations, group averages)
3. Feature engineering: `HouseAge = 2026 - YearBuilt`, Garage mapped to 1/0, `Id` dropped
4. 80/20 train/test split (the dataset has a single file, so it is split manually)
5. `ColumnTransformer` preprocessing: `StandardScaler` for numeric columns, `OneHotEncoder` for categorical columns
6. Compare models with 5-fold cross-validation, including a "predict the mean" baseline
7. Evaluate the final model on the held-out test set (MAE, RMSE, R²)
8. Save the full pipeline with `joblib` for later deployment

## Results

| Model | CV R² (5-fold) |
|---|---|
| Baseline (always predict the mean) | -0.002 |
| Linear Regression | -0.004 |
| Ridge | -0.004 |
| Random Forest | -0.054 |
| Gradient Boosting | -0.046 |

Test set (Random Forest): MAE about $250,000, RMSE about $289,000, R² about -0.07.

## Key finding: this dataset has no predictive signal
- Correlation of `Price` with every numeric feature is close to 0 (Area 0.0015, Bedrooms -0.003, YearBuilt 0.005).
- Average price is nearly identical across Location (about $519k to $557k) and Condition (about $529k to $561k).
- No model beats the "predict the mean" baseline. R² at or below 0 means the models learned nothing.

This indicates the target values are not related to the features (likely randomly generated data). The pipeline is correct and reusable, but its predictions on this data are not meaningful. The same code is intended to be applied to a real-world dataset (Kaggle: House Prices - Advanced Regression Techniques, Ames, Iowa), where price depends strongly on the features.

## Lessons learned
- Always compare against a simple baseline before trusting a model.
- Check correlations and group averages before modeling.
- A pipeline (`Pipeline` + `ColumnTransformer`) keeps preprocessing identical for training and prediction and avoids data leakage.
- A negative R² is a useful signal about the data, not only about the model.

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib

## Project structure
```
.
├── House_Price_Prediction_Dataset.csv
├── house_price_prediction.ipynb      # notebook (or house_price_single_csv.py)
├── house_price_model.joblib          # saved pipeline (optional to commit)
└── README.md
```

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
jupyter notebook house_price_prediction.ipynb
```
Set `PATH` in the load step to the location of the CSV file.

## Next steps
- Apply the pipeline to the Kaggle Ames housing dataset (log-transformed target, outlier removal, extra engineered features, hyperparameter tuning)
- Deploy the saved model as a web app

## Author
Mithil Dave ([@MITHIL-07](https://github.com/MITHIL-07))
