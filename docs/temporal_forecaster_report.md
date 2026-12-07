# Temporal proceeds forecasters (history and event features)

Reproduce (after `build_forecast_dataset.py` from Phase 2):
```
python build_temporal_dataset.py        # ~4 s: per-second ITCH event aggregates, 1.4 MB for 3 days
python train_temporal_forecaster.py     # ~5.5 min on 8 cores, peak ~4.9 GB RAM
```
Outputs go to `outputs/temporal_forecaster/` (CSV/JSON, `plots/`). Models go to `models/temporal_*`. The
snapshot-only model (`models/proceeds_lgbm*`) and `outputs/proceeds_forecaster/` are untouched: the
snapshot model is only loaded and re-scored.

## Result in one paragraph

Adding 30 s of book history and ITCH event counts does **not** produce a forecaster that reliably beats
persistence.
* On the validation day, the best model is the per-horizon **ridge** correction. It improves RMSE by
  **0.25 %** but makes MAE **0.30 % worse**.
* LightGBM with temporal (+ event) features improves RMSE by 0.05 % and worsens MAE by 0.07–0.14 %.
  Every configuration again early-stopped after **one tree**.
* Leave-one-day-out shows no model whose gain holds across days. Ridge's gain on 2019-07-30 turns into
  losses of 0.14 % and 0.27 % RMSE when 2019-01-30 or 2019-03-27 is held out.
* The one-tree LightGBM corrections even change sign on the validation day when the training rows are
  re-sampled.
* The predictable part of the change in proceeds is real but tiny. Ridge reaches R² 0.005 on the
  change, with correlation 0.07, and its predictions are well calibrated on the validation day. That is
  far below day-to-day variation.

## Setup (unchanged from Phase 2)

| | |
|---|---|
| Target | `y = 1e4 * (R_{t+h}(q) / (q * bid_t) - 1)`, fully fillable future sales only |
| Grid | h = 1…10 s, q = 100…1,500 |
| Base | every model predicts `current_cost_bps + correction` and is trained on `y − current_cost_bps` under squared error (LightGBM: `init_score`, `boost_from_average=False`) |
| Split | train 2019-01-30 and 2019-03-27; validate 2019-07-30; test days 2019-10-30 and 2020-01-30 never loaded |
| Final models | refit on all three development days with the validation-chosen settings |
| Evaluation | all 2,970,150 eligible validation examples, identical for every model |
| Sampling | 24 of the 150 (h, q) pairs per training snapshot (950 k rows); 10 per validation snapshot for early stopping and ridge α. Reduced from 40 and 15 in Phase 2 to keep RAM under 8 GB with 217 columns |

## Features (all causal, per trading day)

Features are computed once per one-second snapshot, on each day's own grid. Row t uses the books at
t−30 … t only, and the first 30 s of a day have NaN history, so nothing crosses a day boundary. The
analysis window starts at 10:00, so every training and validation row has full history
(`lobster_replay/temporal_features.py`).

| Group | Features | Count |
|---|---|---|
| 1. Price | best-bid and mid change, bps, over 1, 2, 5, 10, 30 s | 10 |
| 2. Depth | change in cumulative bid and ask depth at levels 1/3/5/10 over the same lags | 40 |
| 3. Cost | change in current cost of the **requested q** over 1, 2, 5, 10 s (gathered per row) | 4 |
| 4. Imbalance | change in imbalance at levels 1/3/5/10 and in microprice over the same lags | 25 |
| 5. Variability | realised mid and best-bid volatility; std of bid and ask depth 1/5/10; windows 5, 10, 30 s | 24 |
| 6. Events | counts and volumes of additions, cancellations (types 2+3) and executions (types 4+5) by side; best-level OFI; trade imbalance; summed over 1, 5, 10, 30 s | 56 |

Notes on the event features:
* **Assignment to seconds.** A message at time τ is counted in second ⌈τ⌉, exactly the messages already
  reflected in the book at that second.
* **Coverage.** The LOBSTER-format message file contains only messages that change the visible 10-level
  book, plus hidden executions. An ITCH replace appears as a cancellation plus an addition.

Feature-set sizes, including `current_cost_bps`, h and q:

| Set | Columns |
|---|---|
| Ridge (temporal + cost) | 106 |
| LightGBM, snapshot + temporal | 161 |
| LightGBM, snapshot + temporal + event | 217 |

**Ridge** fits one regression per horizon on standardised features, with NaN set to the training mean.
α was chosen on the validation early-stopping rows from 1e-4 to 10; the chosen α = 1 is an interior
optimum for RMSE. **LightGBM** uses the same 4-configuration grid and early stopping as Phase 2.

## Validation metrics (2019-07-30, every eligible example)

| Model | MAE bps | RMSE bps | Bias bps | MAE $ | RMSE $ | MAE impr. | RMSE impr. | Dir. acc. |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.7617 | 1.1109 | −0.022 | 12.80 | 21.21 | — | — | 0.492 |
| Snapshot LightGBM (Phase 2) | 0.7625 | 1.1106 | −0.027 | 12.80 | 21.21 | −0.11 % | +0.02 % | 0.518 |
| Ridge, temporal | 0.7640 | 1.1082 | −0.005 | 12.81 | 21.14 | −0.30 % | **+0.25 %** | 0.537 |
| LightGBM, snapshot + temporal | 0.7628 | 1.1104 | −0.026 | 12.81 | 21.20 | −0.14 % | +0.05 % | 0.532 |
| LightGBM, + events | 0.7622 | 1.1103 | −0.020 | 12.80 | 21.20 | −0.07 % | +0.05 % | 0.516 |

* **Direction.** The majority-class rate is 0.508 ("waiting improves proceeds"). Ridge's directional edge
  is about 3 points, falling to 0.528 on non-ties.
* **Per horizon** (`val_metrics_by_h.csv`, plot 1):
  * Ridge's RMSE gain is largest at h = 1 (+0.49 %) and falls to +0.17 % at h = 10.
  * Its MAE is worst at h = 1 (−2.4 %). It moves predictions off the exact-tie mode (y = current cost),
    which squared loss tolerates and absolute loss does not.
  * All LightGBM models are within ±0.1 % RMSE at every h.
* **Per quantity** (plot 2):
  * Ridge's RMSE gain rises with q, from 0.03 % at q = 100 to 0.36 % at q = 1,500, so the cost-history
    features matter for large sales.
  * The LightGBM gains are flat at about 0.05 %.
* **Per (h, q)** (`val_metrics_by_h_q.csv`, plot 3):
  * Ridge's RMSE improvement ranges from −0.09 % to +0.59 % and is positive in 141 of 150 cells.
  * Its MAE improvement is positive in 63 cells.

### Change in proceeds relative to persistence

The quantity predicted is Δ = y − current_cost (the bps change in proceeds from waiting h seconds). The
error on Δ equals the error on y by construction, so the table reports how much of Δ is explained.

| Model | R² on Δ (= 1 − MSE/MSE_pers) | corr(Δ̂, Δ) | slope of Δ on Δ̂ | mean abs Δ̂ (bps) |
|---|---|---|---|---|
| Snapshot LightGBM | 0.0005 | 0.054 | 7.7 | 0.009 |
| Ridge, temporal | **0.0049** | **0.071** | 0.77 | 0.073 |
| LightGBM, snapshot + temporal | 0.0009 | 0.036 | 1.7 | 0.014 |
| LightGBM, + events | 0.0011 | 0.034 | 1.5 | 0.016 |

The mean absolute actual Δ is 0.76 bps. On the validation day, ridge is close to calibrated: binned mean
actual Δ tracks the predicted Δ (plot 5). The one-tree LightGBM corrections are under-dispersed, with
slopes above 1.

## Leave-one-day-out (diagnostic; fixed hyper-parameters, all examples of the held-out day)

RMSE improvement over persistence (MAE in `leave_one_day_out.csv`, plot 4):

| Model | held out 01-30 | held out 03-27 | held out 07-30 |
|---|---|---|---|
| Snapshot LightGBM | +0.09 % | +0.02 % | +0.03 % |
| Ridge, temporal | **−0.14 %** | **−0.27 %** | +0.27 % |
| LightGBM, snapshot + temporal | +0.01 % | +0.03 % | −0.24 % |
| LightGBM, + events | +0.01 % | +0.01 % | −0.32 % |

* **No temporal model improves on all three days.** MAE is worse on all three days for ridge and on two
  of the three days for the temporal LightGBMs.
* **Ridge.** The coefficients learned from the two other days hurt when 2019-01-30 or 2019-03-27 is held
  out, so its validation gain is specific to the 2019-07-30 regime.
* **The 07-30 fold** trains on the same days as the primary validation but draws different sampled
  rows, which re-draws the single LightGBM tree. Its result flips from +0.05 % to −0.24 %. The one-tree
  corrections are noise-level.

## Persistence base: verified in all three places

| Check | Result |
|---|---|
| **Validation scoring.** LightGBM's own early-stopping l2 vs l2 recomputed as `cur + trees` | 1.234796 vs 1.234796 (without the base: 1.474) |
| **Saved-model inference.** Validation models reloaded from disk, run through the live `BookHistory` interface on 60 validation snapshots × 10 × 15 | max \|difference\| from the offline predictions: $0 (LightGBM), $6e-11 (ridge). Omitting the base would change it by up to $61 |
| **Final refit.** Dataset `init_score` vs `current_cost_bps` | identical for both LightGBM models |
| **Final refit.** In-sample MSE vs persistence | 3.424 vs 3.438 and 3.415 vs 3.438 |
| **Final refit.** Reloaded final model vs in-memory model | max difference 0 bps |

Unit tests cover the same: a zero correction reproduces persistence, and ridge and LightGBM give the same
predictions after a save/load round trip.

## Shape of predicted revenue curves (validation, before any correction)

| Model | Non-increasing segments | Concavity violations at 0 tolerance | at ≥ 0.01 ¢/share |
|---|---|---|---|
| Ridge | 0 | 0 % of pairs | 0 |
| LightGBM, snapshot + temporal | 0 | 24.9 % of pairs (all < 0.01 ¢) | 0 |
| LightGBM, + events | 0 | 24.9 % of pairs (all < 0.01 ¢) | 0 |

## Feature importance (LightGBM + events, one tree; not evidence of signal)

* **Gain share by group:** temporal 45 %, event 37 %, snapshot 18 %. The cost-change features were never
  split on.
* **Top features:** 30 s execution count on the bid side, ask price level 5, 30 s std of level-1 ask
  depth, 30 s bid volatility, 10 s OFI.
* **Without events,** the split is temporal 58 % and snapshot 42 %.

## Live interface (`lobster_replay/temporal_forecaster.py`)

```python
from lobster_replay.temporal_forecaster import BookHistory, TemporalProceedsForecaster
f = TemporalProceedsForecaster.load("models/temporal_ridge")       # or temporal_lgbm / temporal_event_lgbm
hist = BookHistory.from_day("2019-07-30", t=40000, with_events=False)   # or push books yourself
hist.push(40001, obs)                                               # obs: Observation / OrderBook / raw row
f.predict_matrix(hist, horizons=[1, 5, 10], quantities=[0, 50, 750, 1500])   # dollars
```

* **History.** Models need the last 31 consecutive one-second books of the same day. Gaps, fractional
  seconds and shorter histories raise errors, and a single book raises `TypeError`.
* **Same rules as Phase 2:** q = 0 returns $0; quantities between grid points are interpolated linearly,
  including 0–100; out-of-range h or q raises `ValueError`.
* **Event models** also need each second's event aggregates (`temporal_features.EVENT_COLUMNS`), passed
  to `push(..., events=...)`.
* **Features are built by the same functions as in training.** A test checks that the live features
  equal the training rows exactly, and that an `Observation` history matches a raw-row history.
* **Latency** for one 10 × 15 grid: ridge 1.4 ms, LightGBM 1.7 ms, LightGBM + events 2.7 ms. Model
  directories are 20–32 KB each.
* **Simulator note.** Under ρ > 0, history should be built from the simulated books the strategy
  observes. Event aggregates come from the market messages, which do not include the strategy's own
  impact.

## Saved models

| Directory | Contents |
|---|---|
| `models/temporal_ridge_train2days`, `models/temporal_ridge` | ridge (validation model, final model) |
| `models/temporal_lgbm_train2days`, `models/temporal_lgbm` | LightGBM, snapshot + temporal |
| `models/temporal_event_lgbm_train2days`, `models/temporal_event_lgbm` | LightGBM, + events |

## Tests

`tests/test_temporal_forecaster.py` has 8 tests:
* causality: future rows do not change past features,
* no history without same-day rows,
* lag, volatility and cost-change definitions,
* event binning into seconds and OFI,
* live features equal training rows for raw-row and `Observation` histories,
* history validation,
* a zero correction equals persistence,
* ridge recovery of a known correction, and save/load,
* LightGBM save/load through a history.

The full suite passes (79 tests).

## Conclusions

* **Use persistence** as the proceeds forecast for the execution algorithms. Ridge is the strongest
  candidate on the validation day, but its gain (0.25 % RMSE, worse MAE) does not survive
  leave-one-day-out.
* **What limits the gain.** Three development days with different regimes, and a target dominated by
  unpredictable mid moves. The temporal features explain under 1 % of the variance of the 1–10 s change.
* **What has more room:** a liquidity-only target (cost against the mid at t + h, where Phase 1 found
  lag-1 reversion), or more development days.
