"""
run_all.py

Runs the full pipeline end to end, in order:
  1. generate_traffic_data.py  - synthesize per-UE + cell traffic
  2. eda_and_resample.py       - resample to 5-min, EDA plots, ACF/PACF
  3. arima_forecast.py         - ARIMA(+Fourier) forecaster + backtest
  4. lstm_forecast.py          - LSTM forecaster + backtest (same windows)
  5. compare_models.py         - RMSE/MAE comparison table + chart
  6. scaling_demo.py           - proactive vs reactive scaling simulation

Run from the project root:  python src/run_all.py
"""

import runpy
import time

STEPS = [
    "src/generate_traffic_data.py",
    "src/eda_and_resample.py",
    "src/arima_forecast.py",
    "src/lstm_forecast.py",
    "src/compare_models.py",
    "src/scaling_demo.py",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n{'=' * 70}\nRunning {step}\n{'=' * 70}")
        t0 = time.time()
        runpy.run_path(step, run_name="__main__")
        print(f"[{step} done in {time.time() - t0:.1f}s]")
