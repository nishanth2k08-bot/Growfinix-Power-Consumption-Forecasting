"""
Task 5: Energy - Power Consumption Forecasting (Time Series)
Growfinix Machine Learning Internship (2026)

Tech Stack: Python, Pandas, Statsmodels (Seasonal Decomposition, ADF Stationarity Test,
            SARIMA / ARIMA, Holt-Winters Exponential Smoothing)
Focus: Analyzing 5 years of daily electricity consumption data (trends, annual & weekly
       seasonality), chronological train/validation/test splits, and forecasting the
       upcoming month (30 days) with 95% confidence intervals.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_create_dataset(csv_path: Path) -> pd.DataFrame:
    """Load or generate 5 years (1,826 days) of daily electricity consumption data (MW)."""
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["Date"])
        return df.sort_values("Date").reset_index(drop=True)

    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2021-01-01", end="2025-12-31", freq="D")
    n = len(dates)
    t = np.arange(n)

    # Trend + dual annual/semi-annual HVAC seasonality + weekly industrial/commercial cycle
    base_load = 31500.0 + 2.4 * t  # steady 5-year demand growth
    day_of_year = dates.dayofyear.to_numpy()
    annual_season = 5200.0 * np.cos(2 * np.pi * (day_of_year - 205) / 365.25)  # summer peak
    winter_bump = 2400.0 * np.cos(4 * np.pi * (day_of_year - 15) / 365.25)    # winter heating bump
    day_of_week = dates.dayofweek.to_numpy()
    weekly_cycle = np.where(day_of_week < 5, 1600.0, -3200.0)                 # lower weekend load
    noise = rng.normal(0.0, 850.0, size=n)

    # Add smooth AR(1) weather shock persistence
    weather_shock = np.zeros(n)
    for i in range(1, n):
        weather_shock[i] = 0.65 * weather_shock[i - 1] + rng.normal(0.0, 550.0)

    consumption_mw = (base_load + annual_season + winter_bump + weekly_cycle + weather_shock + noise).round(2)
    df = pd.DataFrame(
        {
            "Date": dates,
            "Consumption_MW": consumption_mw,
            "Temp_C": (18.0 + 11.5 * np.cos(2 * np.pi * (day_of_year - 205) / 365.25) + rng.normal(0, 2.2, size=n)).round(1),
        }
    )
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Generated 5-year electricity consumption dataset ({len(df):,} days).")
    return df


def compute_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression/forecasting error metrics."""
    return {
        "model": name,
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
    }


def main() -> None:
    print("=" * 68)
    print("TASK 5: POWER CONSUMPTION FORECASTING (ARIMA / SARIMAX & HOLT-WINTERS)")
    print("=" * 68)

    df = load_or_create_dataset(DATA_DIR / "power_consumption_5yr.csv")
    ts = df.set_index("Date")["Consumption_MW"].asfreq("D")
    missing_count = int(ts.isna().sum())
    if missing_count > 0:
        ts = ts.interpolate(method="time")

    # Stationarity Check (ADF Test on raw & first-differenced series)
    adf_raw = adfuller(ts)
    adf_diff = adfuller(ts.diff().dropna())
    print(f"5-Year Span: {ts.index.min().date()} to {ts.index.max().date()} ({len(ts)} days)")
    print(f"ADF Raw p-value: {adf_raw[1]:.4f} | ADF 1st-Diff p-value: {adf_diff[1]:.6f}")

    # Plot 1: 5-Year Time Series & Seasonal Decomposition
    sns.set_theme(style="whitegrid")
    decomp = seasonal_decompose(ts, model="additive", period=365)
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(ts.index, ts.values, color="#1D3557", lw=1.0)
    axes[0].set_title("5-Year Daily Power Consumption (MW)", fontweight="bold")
    axes[1].plot(decomp.trend.index, decomp.trend.values, color="#E63946", lw=2.0)
    axes[1].set_title("Long-Term Trend Component", fontweight="bold")
    axes[2].plot(decomp.seasonal.index, decomp.seasonal.values, color="#2A9D8F", lw=1.0)
    axes[2].set_title("Annual Seasonality Component (Period = 365 days)", fontweight="bold")
    axes[3].plot(decomp.resid.index, decomp.resid.values, color="#6C757D", lw=0.8)
    axes[3].set_title("Residual Component", fontweight="bold")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "01_timeseries_decomposition.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: ACF & PACF for ARIMA order selection
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    plot_acf(ts.diff(7).dropna(), lags=35, ax=axes[0])
    axes[0].set_title("ACF (Weekly Differenced Series)", fontweight="bold")
    plot_pacf(ts.diff(7).dropna(), lags=35, ax=axes[1])
    axes[1].set_title("PACF (Weekly Differenced Series)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "02_acf_pacf_diagnostics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Strict Chronological Train / Validation / Test Split
    # Last 30 days = Test (upcoming month validation); prior 60 days = Validation; rest = Train
    test_horizon = 30
    val_horizon = 60
    train_ts = ts.iloc[: -(val_horizon + test_horizon)]
    val_ts = ts.iloc[-(val_horizon + test_horizon) : -test_horizon]
    test_ts = ts.iloc[-test_horizon:]
    train_val_ts = ts.iloc[:-test_horizon]

    # Baseline: Seasonal Naive (same weekday 7 days prior, repeated)
    naive_val_pred = np.tile(train_ts.iloc[-7:].values, int(np.ceil(val_horizon / 7)))[:val_horizon]

    # Model 1: SARIMAX(2, 1, 1) x (1, 1, 1, 7) capturing weekly cycle + short-term AR/MA
    sarima_val = SARIMAX(
        train_ts,
        order=(2, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarima_val_pred = sarima_val.forecast(steps=val_horizon).values

    # Model 2: Holt-Winters Exponential Smoothing (Additive Trend + Weekly Seasonality)
    hw_val = ExponentialSmoothing(
        train_ts, trend="add", seasonal="add", seasonal_periods=7, damped_trend=True
    ).fit()
    hw_val_pred = hw_val.forecast(steps=val_horizon).values

    val_metrics = [
        compute_metrics("Seasonal Naive Baseline", val_ts.values, naive_val_pred),
        compute_metrics("SARIMA (2,1,1)x(1,1,1,7)", val_ts.values, sarima_val_pred),
        compute_metrics("Holt-Winters ETS", val_ts.values, hw_val_pred),
    ]
    print("\nValidation Set Comparison (60 Days):")
    print(pd.DataFrame(val_metrics).to_string(index=False))

    # Select best model on validation RMSE and evaluate on held-out Test set (final 30 days)
    best_val = min(val_metrics[1:], key=lambda m: m["rmse"])
    selected_name = best_val["model"]

    if "SARIMA" in selected_name:
        final_test_fit = SARIMAX(
            train_val_ts,
            order=(2, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        test_fc = final_test_fit.get_forecast(steps=test_horizon)
        test_pred = test_fc.predicted_mean.values
        test_ci = test_fc.conf_int(alpha=0.05)

        # Retrain on ALL 5 years to forecast the UPCOMING MONTH (next 30 days: Jan 2026)
        full_fit = SARIMAX(
            ts,
            order=(2, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        next_fc = full_fit.get_forecast(steps=30)
        next_pred = next_fc.predicted_mean
        next_ci = next_fc.conf_int(alpha=0.05)
    else:
        final_test_fit = ExponentialSmoothing(
            train_val_ts, trend="add", seasonal="add", seasonal_periods=7, damped_trend=True
        ).fit()
        test_pred = final_test_fit.forecast(steps=test_horizon).values
        resid_std = float(np.std(train_val_ts.values - final_test_fit.fittedvalues.values))
        test_ci = pd.DataFrame(
            {"lower": test_pred - 1.96 * resid_std, "upper": test_pred + 1.96 * resid_std},
            index=test_ts.index,
        )

        full_fit = ExponentialSmoothing(
            ts, trend="add", seasonal="add", seasonal_periods=7, damped_trend=True
        ).fit()
        next_pred = full_fit.forecast(steps=30)
        next_ci = pd.DataFrame(
            {"lower": next_pred.values - 1.96 * resid_std, "upper": next_pred.values + 1.96 * resid_std},
            index=next_pred.index,
        )

    test_metrics = compute_metrics(f"{selected_name} (Test)", test_ts.values, test_pred)
    print(f"\nHeld-Out 30-Day Test Performance ({selected_name}): {test_metrics}")

    # Plot 3: Test Evaluation & Upcoming Month Forecast
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    recent_context = train_val_ts.iloc[-90:]
    axes[0].plot(recent_context.index, recent_context.values, label="Historical (Last 90d)", color="#457B9D")
    axes[0].plot(test_ts.index, test_ts.values, label="Actual Test (30d)", color="#1D3557", lw=2.2)
    axes[0].plot(test_ts.index, test_pred, label=f"{selected_name} Forecast", color="#E63946", lw=2.2, linestyle="--")
    axes[0].fill_between(test_ts.index, test_ci.iloc[:, 0], test_ci.iloc[:, 1], color="#E63946", alpha=0.15, label="95% CI")
    axes[0].set_title(
        f"Test Set Forecast vs. Actuals (MAPE={test_metrics['mape_pct']}% | RMSE={test_metrics['rmse']} MW)",
        fontweight="bold",
    )
    axes[0].set_ylabel("Power Consumption (MW)")
    axes[0].legend()

    tail_history = ts.iloc[-60:]
    axes[1].plot(tail_history.index, tail_history.values, label="Observed (Last 60d)", color="#1D3557", lw=1.8)
    axes[1].plot(next_pred.index, next_pred.values, label="Upcoming Month Forecast (30d)", color="#2A9D8F", lw=2.4)
    axes[1].fill_between(next_pred.index, next_ci.iloc[:, 0], next_ci.iloc[:, 1], color="#2A9D8F", alpha=0.20, label="95% CI")
    axes[1].set_title("Upcoming Month Power Demand Forecast (Next 30 Days)", fontweight="bold")
    axes[1].set_ylabel("Predicted Consumption (MW)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "03_forecast_upcoming_month.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "task": "Task 5: Energy - Power Consumption Forecasting",
        "date_range": [str(ts.index.min().date()), str(ts.index.max().date())],
        "total_days": int(len(ts)),
        "adf_raw_pvalue": round(float(adf_raw[1]), 4),
        "adf_diff_pvalue": round(float(adf_diff[1]), 6),
        "validation_metrics": val_metrics,
        "selected_model": selected_name,
        "test_metrics_30d": test_metrics,
        "upcoming_month_mean_mw": round(float(next_pred.mean()), 2),
        "upcoming_month_peak_mw": round(float(next_pred.max()), 2),
        "upcoming_month_min_mw": round(float(next_pred.min()), 2),
    }
    (BASE_DIR / "outputs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SUCCESS] Task 5 complete. Screenshots and summary saved.")


if __name__ == "__main__":
    main()
