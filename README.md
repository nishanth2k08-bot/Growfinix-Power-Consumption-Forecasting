# Task 5: Energy — Power Consumption Forecasting (Time Series)

**Tech Stack:** Python, Pandas, `Statsmodels` (`seasonal_decompose`, `adfuller`, `SARIMAX`, `ExponentialSmoothing`), Scikit-Learn Metrics

## Objective
Analyze **5 years** (`2021-01-01` to `2025-12-31`, **1,826** daily readings) of electricity consumption data to model trends and seasonality and forecast the upcoming month (**next 30 days**).

## Implementation Process
1. **Decomposition & Stationarity:** Decomposed annual and weekly seasonality (`seasonal_decompose`) and verified stationarity via Augmented Dickey-Fuller (`ADF raw p=0.0028`, `1st-diff p=1e-06`).
2. **Chronological Validation:** Enforced strict temporal splits (Train -> 60-day Validation -> 30-day Test) to prevent future leakage.
3. **Model Selection & Forecast:** Compared Seasonal Naive, `SARIMA(2,1,1)x(1,1,1,7)`, and `Holt-Winters ETS`. Selected **Holt-Winters ETS** (30-day Test MAPE: **4.54%**, RMSE: **1762.48 MW**) and retrained on all 5 years to forecast the upcoming month (Mean: **34326.27 MW**, Peak: **35859.74 MW**).

## Validation Results (60-Day Horizon)
| Model | Val MAE (MW) | Val RMSE (MW) | Val MAPE (%) |
| --- | --- | --- | --- |
| Seasonal Naive Baseline | 2253.4 | 2559.85 | 6.9 |
| SARIMA (2,1,1)x(1,1,1,7) | 2330.43 | 2657.51 | 7.15 |
| Holt-Winters ETS | 1062.97 | 1289.72 | 3.25 |

## Screenshots
![Time Series Decomposition](./screenshots/01_timeseries_decomposition.png)
![ACF and PACF Diagnostics](./screenshots/02_acf_pacf_diagnostics.png)
![Upcoming Month Forecast](./screenshots/03_forecast_upcoming_month.png)
