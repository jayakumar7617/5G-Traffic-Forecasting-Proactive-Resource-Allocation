"""
lstm_forecast.py

Multi-horizon LSTM forecaster for the same cell-level throughput series used
by arima_forecast.py, so the two models are evaluated on identical data and
identical backtest windows.

Approach:
  - sliding window of the last LOOKBACK=36 points (3 hours @5min) as input
  - direct multi-output head that predicts the three horizons in one shot
    (5 min / 30 min / 60 min ahead), which avoids the error accumulation you
    get from recursively feeding 1-step predictions back into the model
  - min-max scaling fit on the training split only (no leakage from test)
  - same rolling-origin windows as the ARIMA backtest, read back from
    outputs/models/arima_backtest_raw.json so RMSE/MAE are computed on
    exactly the same target points for a fair comparison
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
tf.random.set_seed(7)
np.random.seed(7)

LOOKBACK = 36                 # 3 hours of history as input
HORIZON_STEPS = [1, 6, 12]    # 5 / 30 / 60 minutes ahead
HORIZON_NAMES = ["H1_5min", "H6_30min", "H12_60min"]
MAX_H = max(HORIZON_STEPS)

series = pd.read_csv("data/cell_traffic_5min.csv", index_col=0, parse_dates=True)
series = series["cell_dl_throughput_mbps"]
values = series.values.astype("float32")

TRAIN_END = "2026-08-11 23:55:00"
n_train = len(series.loc[:TRAIN_END])

# --- Scale using train-only statistics -----------------------------------
train_min, train_max = values[:n_train].min(), values[:n_train].max()
scaled = (values - train_min) / (train_max - train_min)


def make_supervised(data: np.ndarray, lookback: int, horizons):
    X, Y = [], []
    max_h = max(horizons)
    for i in range(lookback, len(data) - max_h):
        X.append(data[i - lookback:i])
        Y.append([data[i + h - 1] for h in horizons])
    return np.array(X), np.array(Y)


X_all, Y_all = make_supervised(scaled, LOOKBACK, HORIZON_STEPS)
# index i in make_supervised corresponds to predicting from time (i) using
# history up to i-1; align split so that the LSTM never trains on windows
# that peek into the held-out backtest region.
split_point = n_train - LOOKBACK - MAX_H
X_train, Y_train = X_all[:split_point], Y_all[:split_point]

X_train = X_train.reshape((*X_train.shape, 1))

print(f"Training samples: {X_train.shape[0]}, lookback={LOOKBACK}, horizons={HORIZON_STEPS}")

# --- Build the model --------------------------------------------------
model = keras.Sequential([
    layers.Input(shape=(LOOKBACK, 1)),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.15),
    layers.LSTM(32),
    layers.Dropout(0.15),
    layers.Dense(16, activation="relu"),
    layers.Dense(len(HORIZON_STEPS)),  # direct multi-horizon output
])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
model.summary()

early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                            restore_best_weights=True)
history = model.fit(
    X_train, Y_train,
    validation_split=0.12,
    epochs=60,
    batch_size=64,
    callbacks=[early_stop],
    verbose=2,
)

model.save("outputs/models/lstm_traffic_forecaster.keras")

# --- Training curve plot --------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(history.history["loss"], label="train loss")
ax.plot(history.history["val_loss"], label="val loss")
ax.set_title("LSTM training curve (MSE, scaled units)")
ax.set_xlabel("Epoch")
ax.legend()
fig.tight_layout()
fig.savefig("outputs/figures/08_lstm_training_curve.png")
plt.close(fig)

# --- Evaluate on the SAME rolling-origin points used for ARIMA -----------
with open("outputs/models/arima_backtest_raw.json") as f:
    arima_results = json.load(f)

# Reconstruct the origins list identically to arima_forecast.py
N_BACKTEST_ORIGINS = 30
STEP_BETWEEN_ORIGINS = 36
start_idx = n_train
origins = []
for i in range(N_BACKTEST_ORIGINS):
    idx = start_idx + i * STEP_BETWEEN_ORIGINS
    if idx + MAX_H >= len(scaled):
        break
    origins.append(idx)

lstm_results = {h: {"y_true": [], "y_pred": []} for h in HORIZON_NAMES}
example_traces = []

for oi, idx in enumerate(origins):
    window = scaled[idx - LOOKBACK: idx].reshape(1, LOOKBACK, 1)
    pred_scaled = model.predict(window, verbose=0)[0]
    pred = pred_scaled * (train_max - train_min) + train_min
    actual = values[idx: idx + MAX_H]

    for name, h in zip(HORIZON_NAMES, HORIZON_STEPS):
        lstm_results[name]["y_true"].append(float(actual[h - 1]))
        lstm_results[name]["y_pred"].append(float(pred[HORIZON_STEPS.index(h)]))

    if oi in (0, len(origins) // 2):
        full_pred_curve = [None] * (MAX_H)
        for h, p in zip(HORIZON_STEPS, pred):
            full_pred_curve[h - 1] = float(p)
        example_traces.append({
            "origin_time": str(series.index[idx - 1]),
            "actual": values[idx - 12: idx + MAX_H].tolist(),
            "forecast_by_horizon": dict(zip(HORIZON_NAMES, [float(p) for p in pred])),
            "actual_index": [str(x) for x in series.index[idx - 12: idx + MAX_H]],
        })

lstm_metrics = {}
for name in HORIZON_NAMES:
    y_true = np.array(lstm_results[name]["y_true"])
    y_pred = np.array(lstm_results[name]["y_pred"])
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    lstm_metrics[name] = {"rmse": rmse, "mae": mae, "n_test_points": len(y_true)}
    print(f"LSTM {name}: RMSE={rmse:.2f} Mbps, MAE={mae:.2f} Mbps  (n={len(y_true)})")

with open("outputs/tables/lstm_metrics.json", "w") as f:
    json.dump(lstm_metrics, f, indent=2)
with open("outputs/models/lstm_backtest_raw.json", "w") as f:
    json.dump(lstm_results, f)
with open("outputs/models/lstm_examples.json", "w") as f:
    json.dump(example_traces, f, indent=2)

# --- Plot: one example forecast trace, all 3 horizons vs actual ---------
ex = example_traces[0]
fig, ax = plt.subplots(figsize=(9, 4))
idx_all = pd.to_datetime(ex["actual_index"])
ax.plot(idx_all, ex["actual"], label="Actual", color="#1f6feb", marker="o", markersize=3)
origin_time = idx_all[-MAX_H - 1]
for name, h in zip(HORIZON_NAMES, HORIZON_STEPS):
    t = origin_time + pd.Timedelta(minutes=5 * h)
    ax.scatter([t], [ex["forecast_by_horizon"][name]], color="#da3633", zorder=5,
               marker="x", s=60)
ax.axvline(origin_time, color="gray", linestyle=":", linewidth=1)
ax.set_title(f"LSTM multi-horizon forecast example (origin {ex['origin_time']})")
ax.set_ylabel("Cell DL throughput (Mbps)")
ax.legend(["Actual", "LSTM forecast (5/30/60 min)"])
fig.tight_layout()
fig.savefig("outputs/figures/09_lstm_forecast_example.png")
plt.close(fig)

print("Saved LSTM metrics + example forecast plot.")
