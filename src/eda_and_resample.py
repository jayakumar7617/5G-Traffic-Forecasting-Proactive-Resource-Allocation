"""
eda_and_resample.py

Loads the raw 1-minute cell traffic series, resamples it to 5-minute bins
(this is closer to how OAM systems actually poll PM counters, and it keeps
the ARIMA/LSTM training time reasonable), and produces the exploratory plots
used in the report: raw series, one representative UE, daily seasonal
overlay, and ACF/PACF plots used to pick the ARIMA order.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

plt.rcParams["figure.dpi"] = 110

cell_df = pd.read_csv("data/cell_traffic.csv", parse_dates=["timestamp"])
cell_df = cell_df.set_index("timestamp")

# Resample 1-min -> 5-min mean (smooths scheduler-level jitter)
cell_5min = cell_df["cell_dl_throughput_mbps"].resample("5min").mean()
cell_5min.to_frame().to_csv("data/cell_traffic_5min.csv")

ue_df = pd.read_csv("data/ue_traffic.csv", parse_dates=["timestamp"])
ue03 = (ue_df[ue_df.ue_id == "UE_03"]
        .set_index("timestamp")["dl_throughput_mbps"]
        .resample("5min").mean())

# --- Plot 1: full 14-day cell load series -----------------------------
fig, ax = plt.subplots(figsize=(11, 4))
cell_5min.plot(ax=ax, color="#1f6feb", linewidth=0.9)
ax.set_title("Cell-level DL throughput, 14 days @ 5-min resolution")
ax.set_ylabel("Mbps")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig("outputs/figures/01_cell_traffic_14days.png")
plt.close(fig)

# --- Plot 2: one representative UE, 3-day zoom -------------------------
fig, ax = plt.subplots(figsize=(11, 4))
ue03.loc["2026-08-04":"2026-08-06"].plot(ax=ax, color="#da3633", linewidth=1.1)
ax.set_title("UE_03 DL throughput - 3 day zoom (bursts visible)")
ax.set_ylabel("Mbps")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig("outputs/figures/02_ue03_zoom_3days.png")
plt.close(fig)

# --- Plot 3: daily seasonal overlay (each day plotted on top of the other)
fig, ax = plt.subplots(figsize=(9, 5))
tmp = cell_5min.to_frame("load")
tmp["date"] = tmp.index.date
tmp["tod_min"] = tmp.index.hour * 60 + tmp.index.minute
for d, g in tmp.groupby("date"):
    ax.plot(g["tod_min"], g["load"], alpha=0.35, linewidth=1)
ax.set_title("Daily load profile overlay (each line = one day)")
ax.set_xlabel("Minute of day")
ax.set_ylabel("Cell DL throughput (Mbps)")
fig.tight_layout()
fig.savefig("outputs/figures/03_daily_seasonal_overlay.png")
plt.close(fig)

# --- Plot 4: STL-style seasonal decomposition ---------------------------
decomposition = seasonal_decompose(cell_5min, model="additive", period=288)  # 288 = points/day @5min
fig = decomposition.plot()
fig.set_size_inches(10, 7)
fig.tight_layout()
fig.savefig("outputs/figures/04_seasonal_decomposition.png")
plt.close(fig)

# --- Plot 5 & 6: ACF / PACF on the differenced series, to pick ARIMA order
diff1 = cell_5min.diff().dropna()

fig, ax = plt.subplots(figsize=(8, 3.5))
plot_acf(diff1, lags=48, ax=ax)
ax.set_title("ACF of first-differenced cell load")
fig.tight_layout()
fig.savefig("outputs/figures/05_acf_diff1.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.5))
plot_pacf(diff1, lags=48, ax=ax, method="ywm")
ax.set_title("PACF of first-differenced cell load")
fig.tight_layout()
fig.savefig("outputs/figures/06_pacf_diff1.png")
plt.close(fig)

print("5-min series length:", len(cell_5min))
print("Saved 6 figures to outputs/figures/")
