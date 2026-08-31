"""
compare_models.py

Pulls the ARIMA and LSTM metrics computed by the previous two scripts and
builds the side-by-side comparison table (CSV) and bar chart used in the
report.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

with open("outputs/tables/arima_metrics.json") as f:
    arima_metrics = json.load(f)
with open("outputs/tables/lstm_metrics.json") as f:
    lstm_metrics = json.load(f)

horizons = list(arima_metrics.keys())
rows = []
for h in horizons:
    rows.append({
        "Horizon": h,
        "ARIMA_RMSE": round(arima_metrics[h]["rmse"], 2),
        "LSTM_RMSE": round(lstm_metrics[h]["rmse"], 2),
        "ARIMA_MAE": round(arima_metrics[h]["mae"], 2),
        "LSTM_MAE": round(lstm_metrics[h]["mae"], 2),
    })
comp_df = pd.DataFrame(rows)
comp_df["RMSE_winner"] = np.where(comp_df.ARIMA_RMSE < comp_df.LSTM_RMSE, "ARIMA", "LSTM")
comp_df["MAE_winner"] = np.where(comp_df.ARIMA_MAE < comp_df.LSTM_MAE, "ARIMA", "LSTM")
comp_df.to_csv("outputs/tables/model_comparison.csv", index=False)
print(comp_df.to_string(index=False))

# --- Grouped bar chart: RMSE and MAE per horizon per model ---------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(horizons))
width = 0.35

for ax, metric, title in zip(axes, ["RMSE", "MAE"], ["RMSE by horizon", "MAE by horizon"]):
    arima_vals = comp_df[f"ARIMA_{metric}"].values
    lstm_vals = comp_df[f"LSTM_{metric}"].values
    ax.bar(x - width / 2, arima_vals, width, label="ARIMA", color="#da3633")
    ax.bar(x + width / 2, lstm_vals, width, label="LSTM", color="#1f6feb")
    ax.set_xticks(x)
    ax.set_xticklabels([h.split("_")[1] for h in horizons])
    ax.set_ylabel("Mbps")
    ax.set_title(title)
    ax.legend()

fig.suptitle("ARIMA vs LSTM forecast error across horizons (cell DL throughput)")
fig.tight_layout()
fig.savefig("outputs/figures/10_model_comparison_bars.png")
plt.close(fig)

print("\nSaved outputs/tables/model_comparison.csv and outputs/figures/10_model_comparison_bars.png")
