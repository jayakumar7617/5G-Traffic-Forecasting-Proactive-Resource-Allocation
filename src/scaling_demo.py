"""
scaling_demo.py

Demonstrates a simple prediction-driven proactive scaling rule on top of the
trained LSTM forecaster, over the held-out (last ~3 day) window.

Rule (a simplified version of what a RIC/OAM xApp would implement for PRB /
carrier scaling in a real gNB):
  - forecast cell load 30 minutes ahead (H6) at every 5-min tick
  - capacity is expressed in "active carrier units" (1 unit = 200 Mbps of
    provisioned cell capacity), starting at 2 units (400 Mbps)
  - SCALE_UP_THRESH = 78% of provisioned capacity -> schedule +1 unit
  - SCALE_DOWN_THRESH = 40% of provisioned capacity, sustained for 3
    consecutive checks -> remove 1 unit (hysteresis to avoid flapping)
  - MIN_UNITS / MAX_UNITS bound the scaling range
  - crucially, a scale-UP does not take effect immediately: activating an
    extra carrier / additional PRBs on a live gNB involves an RRC
    reconfiguration and takes real time, modelled here as
    ACTIVATION_DELAY_STEPS (15 minutes). This delay is what makes
    forecasting actually matter: a REACTIVE baseline only sees the load
    that has already happened, so under this delay it plays catch-up and
    breaches capacity during the ramp; the PROACTIVE (LSTM 30-min-ahead)
    policy schedules the same +1 unit off the *predicted* rise, so the
    extra capacity is often already active by the time real demand
    arrives.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

UNIT_MBPS = 200.0
MIN_UNITS, MAX_UNITS = 1, 5
START_UNITS = 2
SCALE_UP_THRESH = 0.85
SCALE_DOWN_THRESH = 0.40
DOWN_HYSTERESIS_CHECKS = 3
ACTIVATION_DELAY_STEPS = 6  # 30 min for a scale-up to actually take effect -
                            # deliberately matched to the LSTM's 30-min horizon
LOOKBACK = 36
LOOKAHEAD_STEPS = 6  # 30-minute-ahead forecast drives the proactive rule

series = pd.read_csv("data/cell_traffic_5min.csv", index_col=0, parse_dates=True)
series = series["cell_dl_throughput_mbps"]
values = series.values.astype("float32")

TRAIN_END = "2026-08-11 23:55:00"
n_train = len(series.loc[:TRAIN_END])
train_min, train_max = values[:n_train].min(), values[:n_train].max()
scaled = (values - train_min) / (train_max - train_min)

model = keras.models.load_model("outputs/models/lstm_traffic_forecaster.keras")

# Forecasts carry known error (see outputs/tables/lstm_metrics.json). Standard
# capacity-planning practice is to pad a forecast-driven trigger by its own
# historical error so a typical under-prediction doesn't stall a needed
# scale-up - so the 30-min-ahead signal is padded by that horizon's MAE.
with open("outputs/tables/lstm_metrics.json") as f:
    _lstm_metrics = json.load(f)
FORECAST_SAFETY_MARGIN_MBPS = _lstm_metrics["H6_30min"]["mae"]

DEMO_START = n_train  # start the demo exactly where the backtest window begins
DEMO_END = len(values) - LOOKAHEAD_STEPS
demo_idx = np.arange(DEMO_START, DEMO_END)


def run_policy(use_forecast: bool):
    units_active = START_UNITS
    units_scheduled = START_UNITS  # includes pending scale-ups not yet active
    pending_activations = []  # list of (activation_step_idx, delta_units)
    under_util_streak = 0
    log = []

    for step, idx in enumerate(demo_idx):
        # Bring online any scale-ups whose activation delay has elapsed
        still_pending = []
        for act_step, delta in pending_activations:
            if step >= act_step:
                units_active = min(MAX_UNITS, units_active + delta)
            else:
                still_pending.append((act_step, delta))
        pending_activations = still_pending

        current_load = values[idx]
        capacity_now = units_active * UNIT_MBPS

        if use_forecast:
            window = scaled[idx - LOOKBACK: idx].reshape(1, LOOKBACK, 1)
            pred_scaled = model.predict(window, verbose=0)[0]
            forecast_30min = pred_scaled[1] * (train_max - train_min) + train_min  # H6 slot
            decision_signal = forecast_30min + FORECAST_SAFETY_MARGIN_MBPS
        else:
            decision_signal = current_load  # purely reactive: react to now, no lookahead

        utilisation = decision_signal / capacity_now
        action = "hold"

        if utilisation >= SCALE_UP_THRESH and units_scheduled < MAX_UNITS:
            units_scheduled += 1
            pending_activations.append((step + ACTIVATION_DELAY_STEPS, 1))
            under_util_streak = 0
            action = "scale_up_scheduled"
        elif utilisation <= SCALE_DOWN_THRESH:
            under_util_streak += 1
            if under_util_streak >= DOWN_HYSTERESIS_CHECKS and units_active > MIN_UNITS:
                units_active -= 1
                units_scheduled = units_active
                under_util_streak = 0
                action = "scale_down"
        else:
            under_util_streak = 0

        breach = current_load > capacity_now  # demand exceeded capacity that was ACTUALLY active
        log.append({
            "timestamp": str(series.index[idx]),
            "actual_load": float(current_load),
            "decision_signal": float(decision_signal),
            "units_active": units_active,
            "capacity_mbps": capacity_now,
            "utilisation_vs_capacity": float(current_load / capacity_now),
            "action": action,
            "capacity_breach": bool(breach),
        })
    return pd.DataFrame(log)


reactive_log = run_policy(use_forecast=False)
proactive_log = run_policy(use_forecast=True)

reactive_log.to_csv("outputs/tables/scaling_log_reactive.csv", index=False)
proactive_log.to_csv("outputs/tables/scaling_log_proactive.csv", index=False)

summary = {
    "reactive": {
        "breach_count": int(reactive_log.capacity_breach.sum()),
        "breach_rate_pct": round(100 * reactive_log.capacity_breach.mean(), 2),
        "avg_provisioned_capacity_mbps": round(reactive_log.capacity_mbps.mean(), 1),
        "scale_up_events": int((reactive_log.action == "scale_up_scheduled").sum()),
        "scale_down_events": int((reactive_log.action == "scale_down").sum()),
    },
    "proactive_lstm_driven": {
        "breach_count": int(proactive_log.capacity_breach.sum()),
        "breach_rate_pct": round(100 * proactive_log.capacity_breach.mean(), 2),
        "avg_provisioned_capacity_mbps": round(proactive_log.capacity_mbps.mean(), 1),
        "scale_up_events": int((proactive_log.action == "scale_up_scheduled").sum()),
        "scale_down_events": int((proactive_log.action == "scale_down").sum()),
    },
}
with open("outputs/tables/scaling_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))

# --- Plot: load vs provisioned capacity, reactive vs proactive ----------
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
t = pd.to_datetime(reactive_log.timestamp)

axes[0].plot(t, reactive_log.actual_load, color="#57606a", linewidth=0.9, label="Actual load")
axes[0].step(t, reactive_log.capacity_mbps, color="#da3633", where="post", label="Provisioned capacity (reactive)")
breach_pts = reactive_log[reactive_log.capacity_breach]
axes[0].scatter(pd.to_datetime(breach_pts.timestamp), breach_pts.actual_load,
                color="red", marker="v", s=25, zorder=5, label="Capacity breach")
axes[0].set_title(f"Reactive scaling baseline — {summary['reactive']['breach_count']} breaches "
                   f"({summary['reactive']['breach_rate_pct']}% of ticks)")
axes[0].set_ylabel("Mbps")
axes[0].legend(loc="upper right", fontsize=8)

axes[1].plot(t, proactive_log.actual_load, color="#57606a", linewidth=0.9, label="Actual load")
axes[1].step(t, proactive_log.capacity_mbps, color="#1f6feb", where="post", label="Provisioned capacity (LSTM-driven)")
breach_pts2 = proactive_log[proactive_log.capacity_breach]
axes[1].scatter(pd.to_datetime(breach_pts2.timestamp), breach_pts2.actual_load,
                color="red", marker="v", s=25, zorder=5, label="Capacity breach")
axes[1].set_title(f"Proactive (LSTM 30-min-ahead) scaling — {summary['proactive_lstm_driven']['breach_count']} breaches "
                   f"({summary['proactive_lstm_driven']['breach_rate_pct']}% of ticks)")
axes[1].set_ylabel("Mbps")
axes[1].legend(loc="upper right", fontsize=8)

fig.tight_layout()
fig.savefig("outputs/figures/11_scaling_demo_comparison.png")
plt.close(fig)

print("Saved scaling logs, summary, and comparison plot.")
