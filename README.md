# Time-Series Forecasting of UE/Cell Traffic Load for Proactive Resource Allocation

WIPRO 5G Capstone — Slot 25

Predicts short-term downlink throughput at a 5G small cell so that the RAN
can scale carrier/PRB capacity **before** demand arrives instead of reacting
after congestion is already happening. Two forecasting families are built
and compared (ARIMA and LSTM), and their outputs are fed into a small
rule-based proactive scaling simulator.

## What's in this repo

```
wipro-5g-forecasting/
├── data/                       # synthesized per-UE & cell traffic (CSV)
├── src/
│   ├── generate_traffic_data.py   # step 1: synthesize UE + cell load
│   ├── eda_and_resample.py        # step 2: resample, EDA, ACF/PACF
│   ├── arima_forecast.py          # step 3: ARIMA(+Fourier) + backtest
│   ├── lstm_forecast.py           # step 4: LSTM + backtest (same windows)
│   ├── compare_models.py          # step 5: RMSE/MAE comparison table+chart
│   ├── scaling_demo.py            # step 6: proactive vs reactive scaling
│   └── run_all.py                 # runs steps 1-6 in order
├── outputs/
│   ├── figures/                # all PNG plots referenced in the report
│   ├── tables/                 # metrics, comparison CSV, scaling logs (CSV/JSON)
│   └── models/                 # saved LSTM model + raw backtest predictions
├── WIPRO_5G_Capstone_Slot25_Report.docx   # full write-up with screenshots
├── requirements.txt
└── README.md
```

## Problem being solved

A cell's downlink load is not flat — it has a strong daily pattern, a
weekday/weekend pattern, and per-UE bursts (video calls, large downloads).
If a RAN controller only reacts to congestion *after* it happens, users see
degraded throughput while extra carriers/PRBs are being brought online
(that activation itself is not instant). Forecasting the load a few minutes
to an hour ahead lets the network pre-position capacity so it's ready by the
time the demand actually arrives.

## Data

No live RAN PM-counter export was available for this capstone, so a
synthetic but statistically realistic dataset was generated in
`generate_traffic_data.py`:

- 12 UEs, 14 days, 1-minute sampling
- each UE has its own throughput-capability tier, an AR(1) correlated noise
  process (not independent per-minute noise — real scheduler load doesn't
  behave that way), and Poisson-arrival "burst" events (calls/downloads)
- a diurnal profile (morning + evening busy hour) and a weekly profile
  (lighter weekend load), plus a slow two-week upward trend
- the cell-level series used for forecasting is the per-minute sum across
  all 12 UEs, i.e. what a gNB scheduler/OAM system would actually expose

The cell series is then resampled to 5-minute bins for modelling
(`eda_and_resample.py`) — this matches typical PM-counter polling intervals
and keeps both models fast to iterate on.

## Models

**ARIMA** (`arima_forecast.py`) — ARIMA(2,1,2) fitted with the daily cycle
supplied as Fourier-term exogenous regressors (sin/cos at the 288-sample
daily period and 3 harmonics), rather than a full seasonal
`SARIMAX(...,(P,D,Q,288))`. A full seasonal fit at period 288 was tried
first; its state vector scales with the seasonal period and a single fit
took several minutes, which isn't workable for iterating. The Fourier-term
approach is the standard, much cheaper alternative for long seasonal
periods and fits in ~3 seconds.

**LSTM** (`lstm_forecast.py`) — a small 2-layer LSTM (64 → 32 units) that
takes the last 36 points (3 hours of history) and outputs three horizons
directly in one shot (5 / 30 / 60 minutes ahead), rather than recursively
feeding 1-step predictions back in (which compounds error). Scaling is
fit on the training split only.

Both models are backtested with the **same** rolling-origin windows (30
origins, 3 hours apart, in the final ~3 held-out days) so the RMSE/MAE
comparison is apples-to-apples.

## Results

| Horizon | ARIMA RMSE | LSTM RMSE | ARIMA MAE | LSTM MAE |
|---|---|---|---|---|
| 5 min  | 84.0 | **68.2** | 40.8 | **35.4** |
| 30 min | 64.1 | **44.0** | 34.5 | **33.2** |
| 60 min | **51.4** | 47.0 | **33.5** | 39.1 |

(full numbers in `outputs/tables/model_comparison.csv`)

LSTM wins at short/medium horizons; ARIMA is competitive again at 60
minutes. Both models struggle most right at the steep diurnal edges (the
sharp evening-to-night drop-off) — see the report for the example plots.

## Proactive scaling demo

`scaling_demo.py` runs a simple threshold + hysteresis scaling rule twice
over the held-out window:

- **reactive** — scales off the *current* measured load
- **proactive** — scales off the LSTM's 30-minute-ahead forecast (plus a
  safety margin equal to that horizon's own historical MAE)

Both share a realistic constraint: a scale-up doesn't take effect for 30
minutes (an RRC reconfiguration / extra-carrier activation isn't instant).
Under that constraint, in this run:

| Policy | Capacity breaches | Avg. provisioned capacity |
|---|---|---|
| Reactive | 4 | 638.5 Mbps |
| Proactive (LSTM-driven) | **0** | 677.9 Mbps |

The proactive policy eliminates breaches at the cost of a modestly higher
average provisioned capacity — a standard, expected trade-off in capacity
planning, and the actual point of forecasting-driven scaling.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the entire pipeline (takes a few minutes, most of it LSTM training):

```bash
python src/run_all.py
```

Or run steps individually, in order, from the project root:

```bash
python src/generate_traffic_data.py
python src/eda_and_resample.py
python src/arima_forecast.py
python src/lstm_forecast.py
python src/compare_models.py
python src/scaling_demo.py
```

All figures land in `outputs/figures/`, all tables/metrics in
`outputs/tables/`, and the trained LSTM + raw backtest predictions in
`outputs/models/`.

## Notes / limitations

- Traffic is synthesized, not collected from a live gNB — the generator is
  documented in `generate_traffic_data.py` so the assumptions are explicit.
- 14 days is not enough history to reliably learn a weekly seasonal
  component; the models here focus on the daily cycle.
- The scaling rule is intentionally simple (fixed thresholds + hysteresis)
  to keep the demo readable; a production RIC xApp would tune thresholds
  per cell and likely combine this with a cost model.
