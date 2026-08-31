"""
arima_forecast.py

Forecasts the cell-level throughput series with ARIMA.

Note on the seasonal component: a full seasonal ARIMA, i.e.
SARIMAX(order, seasonal_order=(P,D,Q,288)), was tried first but its state
vector grows with the seasonal period (288 five-minute bins per day), and a
single fit took several minutes on this machine - not practical for a
capstone iteration loop. The standard, much cheaper alternative used here is
to model the strong daily cycle with a small set of Fourier terms
(sin/cos at the daily frequency and its harmonics) supplied to ARIMA as
exogenous regressors, and let the ARIMA(p,d,q) part handle the remaining
short-range autocorrelation. This is the same trick pmdarima/Prophet-style
pipelines use for long seasonal periods.

Evaluation: rolling-origin backtest at three horizons (5 / 30 / 60 minutes).
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DAILY_PERIOD = 288          # 5-min bins per day
N_HARMONICS = 4              # Fourier harmonics used to encode the daily cycle
HORIZONS = {"H1_5min": 1, "H6_30min": 6, "H12_60min": 12}
N_BACKTEST_ORIGINS = 30
STEP_BETWEEN_ORIGINS = 36    # 3-hour spacing between rolling backtest points

series = pd.read_csv("data/cell_traffic_5min.csv", index_col=0, parse_dates=True)
series = series["cell_dl_throughput_mbps"]

TRAIN_END = "2026-08-11 23:55:00"
train = series.loc[:TRAIN_END]
full = series

print(f"Training window: {train.index[0]} -> {train.index[-1]}  ({len(train)} points)")


def fourier_features(t_index: np.ndarray, period: int, n_harm: int) -> np.ndarray:
    cols = []
    for k in range(1, n_harm + 1):
        cols.append(np.sin(2 * np.pi * k * t_index / period))
        cols.append(np.cos(2 * np.pi * k * t_index / period))
    return np.column_stack(cols)


t_full = np.arange(len(full))
exog_full = fourier_features(t_full, DAILY_PERIOD, N_HARMONICS)
exog_train = exog_full[: len(train)]

# Order (2,1,2) chosen from the ACF/PACF of the differenced series (figs
# 05/06): a clear cut-off around lag 2 after one regular difference.
order = (2, 1, 2)

model = SARIMAX(
    train.values,
    order=order,
    exog=exog_train,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
fit = model.fit(disp=False, maxiter=100, method="lbfgs")
print(fit.summary().tables[0])
with open("outputs/tables/arima_model_summary.txt", "w") as f:
    f.write(str(fit.summary()))

# --- Rolling-origin multi-horizon backtest --------------------------------
max_h = max(HORIZONS.values())
start_idx = len(train)
origins = []
for i in range(N_BACKTEST_ORIGINS):
    idx = start_idx + i * STEP_BETWEEN_ORIGINS
    if idx + max_h >= len(full):
        break
    origins.append(idx)

results = {h: {"y_true": [], "y_pred": []} for h in HORIZONS}
example_traces = []

for oi, idx in enumerate(origins):
    history = full.values[:idx]
    hist_exog = exog_full[:idx]
    fut_exog = exog_full[idx: idx + max_h]

    refit = fit.apply(history, exog=hist_exog, refit=False)
    fc = refit.get_forecast(steps=max_h, exog=fut_exog).predicted_mean
    actual = full.values[idx: idx + max_h]

    for name, h in HORIZONS.items():
        results[name]["y_true"].append(float(actual[h - 1]))
        results[name]["y_pred"].append(float(fc[h - 1]))

    if oi in (0, len(origins) // 2):
        example_traces.append({
            "origin_time": str(full.index[idx - 1]),
            "actual": full.values[idx - 12: idx + max_h].tolist(),
            "forecast": fc.tolist(),
            "actual_index": [str(x) for x in full.index[idx - 12: idx + max_h]],
        })

arima_metrics = {}
for name in HORIZONS:
    y_true = np.array(results[name]["y_true"])
    y_pred = np.array(results[name]["y_pred"])
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    arima_metrics[name] = {"rmse": rmse, "mae": mae, "n_test_points": len(y_true)}
    print(f"ARIMA {name}: RMSE={rmse:.2f} Mbps, MAE={mae:.2f} Mbps  (n={len(y_true)})")

with open("outputs/tables/arima_metrics.json", "w") as f:
    json.dump(arima_metrics, f, indent=2)

with open("outputs/models/arima_backtest_raw.json", "w") as f:
    json.dump(results, f)
with open("outputs/models/arima_examples.json", "w") as f:
    json.dump(example_traces, f, indent=2)

ex = example_traces[0]
fig, ax = plt.subplots(figsize=(9, 4))
idx_all = pd.to_datetime(ex["actual_index"])
ax.plot(idx_all, ex["actual"], label="Actual", color="#1f6feb", marker="o", markersize=3)
fc_idx = idx_all[-max_h:]
ax.plot(fc_idx, ex["forecast"], label="ARIMA forecast", color="#da3633",
        linestyle="--", marker="x", markersize=5)
ax.axvline(idx_all[-max_h - 1], color="gray", linestyle=":", linewidth=1)
ax.set_title(f"ARIMA(2,1,2)+Fourier forecast example (origin {ex['origin_time']})")
ax.set_ylabel("Cell DL throughput (Mbps)")
ax.legend()
fig.tight_layout()
fig.savefig("outputs/figures/07_arima_forecast_example.png")
plt.close(fig)

print("Saved ARIMA metrics + example forecast plot.")
