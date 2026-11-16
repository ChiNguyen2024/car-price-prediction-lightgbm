# Car Price Prediction
ML model for quick market price estimation of used cars based on technical specifications.

## Data
- **Source:** local used car sales service 
- **Size:** 354,368 records, 16 features
- **Features:** technical specifications (body type, gearbox, power, mileage, brand, model), listing dates, price (target variable)

## Workflow
- Data preprocessing: type conversion (datetime), filling missing values in categorical features, removing explicit and implicit duplicates
- Distribution analysis and anomaly removal (price ≤ 100, power ≤ 20, zero registration month)
- Correlation analysis (Phik)
- Two pipelines: Linear Regression (OHE + StandardScaler) and LightGBM (native categorical feature support)
- Model comparison across three metrics: RMSE, training time, prediction time

## Key Findings
- **Linear Regression:** RMSE ≈ 3158.5 (exceeds threshold of 2500), fit_time = 37.05 sec, pred_time = 0.5 sec
- **LightGBM:** RMSE ≈ 1646.6, fit_time = 3.83 sec, pred_time = 1.91 sec
- **Final model:** LightGBM, test RMSE = 1626.8 — the only model meeting the client's quality requirements
- **Recommendation:** LightGBM selected as the production model — delivers fast and accurate price estimates for app users

## Tech Stack
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Pandas](https://img.shields.io/badge/Pandas-lightgrey)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-lightgrey)
![LightGBM](https://img.shields.io/badge/LightGBM-lightgrey)
![Phik](https://img.shields.io/badge/Phik-lightgrey)
![Seaborn](https://img.shields.io/badge/Seaborn-lightgrey)

## Repository Structure
```
├── car_price_prediction_lightgbm.ipynb  # main notebook
└── README.md
```
