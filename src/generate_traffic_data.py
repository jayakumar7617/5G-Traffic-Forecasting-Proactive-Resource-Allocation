"""
generate_traffic_data.py

Synthesizes per-UE (User Equipment) downlink throughput time series for a
single 5G small cell, sampled every 1 minute over 14 days.

Real 5G RAN counters (PM counters such as DRB.UEThpDl, RRU.PrbUsedDl) were not
available for this capstone, so the series below is built to reproduce the
statistical properties reported for cellular traffic in the literature:
  - a strong diurnal (24h) cycle with a morning and an evening peak
  - a weaker weekly cycle (weekday vs weekend)
  - a slow trend component (network load creeping up over the two weeks)
  - autocorrelated noise (an AR(1) process) instead of pure white noise,
    since real RF/scheduler load does not jump independently every minute
  - occasional short "burst" events (video call / large download) per UE
  - a cell-level series obtained by summing all active UEs, which is what
    the RAN scheduler / OAM system would actually expose for admission
    control and PRB allocation decisions

Output: data/ue_traffic.csv, data/cell_traffic.csv
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

N_UES = 12
DAYS = 14
FREQ_MIN = 1  # sampling interval in minutes
POINTS_PER_DAY = 24 * 60 // FREQ_MIN
N_POINTS = POINTS_PER_DAY * DAYS

START = pd.Timestamp("2026-08-01 00:00:00")
timestamps = pd.date_range(START, periods=N_POINTS, freq=f"{FREQ_MIN}min")


def diurnal_profile(minute_of_day: np.ndarray) -> np.ndarray:
    """Two Gaussian bumps (morning ~09:30, evening ~20:30) on a low baseline,
    which is a common simplification of cellular busy-hour behaviour."""
    hour = minute_of_day / 60.0
    morning = np.exp(-((hour - 9.5) ** 2) / (2 * 2.2 ** 2))
    evening = np.exp(-((hour - 20.5) ** 2) / (2 * 2.6 ** 2))
    night_floor = 0.12
    return night_floor + 0.55 * morning + 0.75 * evening


def ar1_noise(n: int, phi: float, sigma: float) -> np.ndarray:
    """AR(1) correlated noise: x_t = phi * x_{t-1} + eps_t."""
    x = np.zeros(n)
    eps = rng.normal(0, sigma, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def burst_events(n: int, rate_per_day: float, mean_len_min: int, amp: float) -> np.ndarray:
    """Poisson-arrival rectangular bursts to emulate video calls / large
    downloads on a given UE."""
    series = np.zeros(n)
    n_events = rng.poisson(rate_per_day * DAYS)
    starts = rng.integers(0, n, n_events)
    for s in starts:
        length = max(1, int(rng.exponential(mean_len_min)))
        end = min(n, s + length)
        series[s:end] += amp * rng.uniform(0.6, 1.0)
    return series


records = []
minute_of_day = np.array([ (i % POINTS_PER_DAY) * FREQ_MIN for i in range(N_POINTS) ])
day_index = np.array([ i // POINTS_PER_DAY for i in range(N_POINTS) ])
is_weekend = ((day_index + START.dayofweek) % 7 >= 5).astype(float)

base_diurnal = diurnal_profile(minute_of_day)
weekly_scale = np.where(is_weekend, 0.72, 1.0)     # lighter weekend office/cell load
trend = 1.0 + 0.015 * (day_index / DAYS)           # ~1.5% gradual growth over 2 weeks

for ue_id in range(1, N_UES + 1):
    # Each UE has its own capability tier (device/plan) and behavioural noise
    peak_mbps = rng.uniform(35, 95)          # per-UE peak DL throughput capability
    phi = rng.uniform(0.55, 0.75)
    sigma = peak_mbps * rng.uniform(0.03, 0.06)

    seasonal = base_diurnal * weekly_scale * trend * peak_mbps
    noise = ar1_noise(N_POINTS, phi, sigma)
    bursts = burst_events(N_POINTS, rate_per_day=0.8, mean_len_min=12,
                           amp=peak_mbps * rng.uniform(0.4, 0.9))

    thpt = seasonal + noise + bursts
    thpt = np.clip(thpt, 0.05, None)  # throughput cannot be negative

    df_ue = pd.DataFrame({
        "timestamp": timestamps,
        "ue_id": f"UE_{ue_id:02d}",
        "dl_throughput_mbps": thpt.round(3),
    })
    records.append(df_ue)

ue_df = pd.concat(records, ignore_index=True)

# Cell-level aggregate = sum of all UEs currently attached (what the gNB
# scheduler / OAM layer reports as PRB / cell throughput utilisation)
cell_df = (
    ue_df.groupby("timestamp")["dl_throughput_mbps"]
    .sum()
    .reset_index()
    .rename(columns={"dl_throughput_mbps": "cell_dl_throughput_mbps"})
)

ue_df.to_csv("data/ue_traffic.csv", index=False)
cell_df.to_csv("data/cell_traffic.csv", index=False)

print(f"UE-level rows: {len(ue_df):,}  |  Cell-level rows: {len(cell_df):,}")
print(f"Date range: {timestamps[0]} -> {timestamps[-1]}")
print(cell_df.describe().round(2))
