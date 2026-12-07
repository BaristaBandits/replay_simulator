# Joint execution-proceeds forecaster (LightGBM vs persistence)

Reproduce:
```
python build_forecast_dataset.py        # ~10 s
python train_proceeds_forecaster.py     # ~1.5 min on 8 cores
```
Outputs go to `outputs/proceeds_forecaster/` (metrics CSV/JSON, `plots/`), which is git-ignored. The
models are saved to `models/`.

## Result in one paragraph

With features from the current snapshot only, LightGBM does **not** beat persistence on the validation
day:
* MAE is 0.7625 vs 0.7617 bps (−0.11 %), and RMSE is 1.1106 vs 1.1109 bps (+0.02 %).
* Every hyperparameter configuration early-stopped after **one tree**. The selected model's predictions
  differ from persistence by 0.009 bps on average.
* The saved forecaster is effectively the persistence forecaster plus one small correction tree.
* The current order book carries no stable information about proceeds 1–10 s ahead beyond what
  persistence already uses. This matches Phase 1: proceeds variance at these horizons is dominated by
  unpredictable mid moves, and the liquidity mean-reversion we saw lives in *changes*, which need
  history features.

## Setup

| | |
|---|---|
| Train | 2019-01-30, 2019-03-27 |
| Validation (selection, early stopping, all metrics) | 2019-07-30 |
| Test (never loaded) | 2019-10-30, 2020-01-30 |
| Final model | refit on all three development days with the early-stopped number of rounds (`models/proceeds_lgbm/`) |
| Decision times | 10:00–15:30, every second (19,801 per day) |
| Grid | h = 1…10 s, q = 100…1,500 shares, so 150 (h, q) pairs per snapshot |
| Target | `1e4 * (R_{t+h}(q) / (q * bid_t) - 1)`; proceeds are rebuilt as `q * bid_t * (1 + y/1e4)` |
| Features (58) | 10 bid and ask prices in bps of the best bid, 10 bid and ask volumes, spread (bps, cents), bid and ask depth and imbalance at levels 1/3/5/10, microprice (bps), current cost for q, h, q |

**Eligibility.** Only fully fillable future sales are labelled. Partial fills are excluded, never treated
as complete: 1,020 of 2,970,150 examples on 2019-01-30 (only at q ≥ 600, at most 0.1 % per (h, q)), and
none on the other two days. Per-(h, q) fractions are in `exclusions.csv`. Rows the current book cannot
fill are also excluded, because they have no persistence base; there are none in the data. Both models are
scored on the identical eligible set: all 2,970,150 validation examples.

## Validation metrics (2019-07-30, every eligible example)

| | LightGBM | Persistence |
|---|---|---|
| MAE (bps) | 0.7625 | 0.7617 |
| RMSE (bps) | 1.1106 | 1.1109 |
| Bias, predicted − actual (bps) | −0.027 | −0.022 |
| MAE ($ proceeds) | 12.80 | 12.80 |
| RMSE ($ proceeds) | 21.21 | 21.21 |
| Bias ($) | −0.45 | −0.36 |
| Directional accuracy, "waiting improves proceeds" | 0.518 | 0.492 (always predicts "no") |

* **Majority baseline.** The majority-class accuracy is 0.508: 50.8 % of examples improve by waiting,
  and 4.2 % are exact ties. LightGBM's directional edge is about 1 point, appearing only for h ≥ 2. At
  h = 1 it is below the majority rate (0.528 vs 0.532).
* **By (h, q).** MAE improvement runs from −2.0 % (h = 1, q = 100) to 0.0 %. RMSE improvement runs from
  −0.04 % to +0.05 %.
* **Persistence error** grows with horizon (MAE 0.30 bps at 1 s, 1.09 bps at 10 s) and is almost flat in
  q, so price moves, not depth, set the error.

**Plots** (`outputs/proceeds_forecaster/plots/`):
1. MAE vs horizon
2. MAE vs quantity
3. MAE heatmaps
4. Improvement heatmaps
5. Actual vs predicted
6. Feature importance

The importances describe the single tree and are not evidence of signal.

## Shape of predicted revenue curves (before any correction)

On the validation day, curves q ↦ R̂(q) with R̂(0) = 0 were checked: 198,010 snapshot-horizon curves,
15 segments each.
* **Increasing:** no violations.
* **Concave** (marginal price per share non-increasing): 24.9 % of adjacent segment pairs violate at
  zero tolerance, all by less than 0.01 ¢ per share. There are 0 violations at a tolerance of 0.01 ¢,
  0.1 ¢ or 1 ¢.
* **Realised curves:** 0 violations, as expected.
* **The first, non-residual attempt** (below) was much worse: 8 % of pairs, and 85 % of curves, broke
  concavity by more than 1 ¢ per share. Tree models do not guarantee this shape. If later versions move
  further from persistence, re-check it or add a monotone or concave correction.

## Implementation decisions

* **Boosting starts from persistence.** LightGBM gets `init_score = current_cost_bps` and
  `boost_from_average = False`, so the trees learn the correction `y − current_cost_bps`. The prediction
  is `current_cost_bps + trees`, and the target definition is unchanged.
* **Why.** The first run started from the training-day average, as LightGBM does by default. It stopped
  after 5–13 trees and was **5.1 % worse than persistence in MAE** (0.801 vs 0.762 bps), because it never
  learned the identity "future book ≈ current book".
* **The drift and sign-stability diagnostic** (run in the scratchpad, development days only):
  * Mean residual drift differs by day: +0.14 bps at 10 s on 2019-01-30, ≈ 0 on 2019-03-27, +0.04 on
    2019-07-30.
  * Removing it does not help: the model still stops at one tree.
  * The correlation of imbalance and microprice with the residual changes sign between days.
  * An OLS model on those two features is worse than persistence on validation.
* **Sampling.**
  * Each training snapshot contributes 40 of its 150 (h, q) pairs, drawn uniformly without replacement
    with a fixed seed: 1.58 M rows × 58 float32 features, 367 MB, held in memory only.
  * Early stopping uses 15 pairs per validation snapshot (297 k rows).
  * Reported metrics use every validation example.
  * Nothing is expanded 150× on disk. Per-day inputs are the 1-second book (about 1.2 MB of Parquet) plus
    the Phase-1 curves (about 2 MB). Rows are gathered on the fly by `assemble`.
* **Hyperparameter search.** 4 configurations (num_leaves 15–127, min_data_in_leaf 500–2,000),
  learning rate 0.05, feature and bagging fraction 0.8, L2 penalty 1, early stopping after 100 rounds.
  Selected by validation RMSE on the early-stopping rows. All four stopped at one tree.
* **Labels** are float64, so dollar curves rebuilt from them are exact. Features are float32.
* **Alignment.** Features come from the last book at or before t. Labels use the Phase-1 curves at exactly
  t + h on the same day (`targets.future_index`). Absolute prices are never features.

## Prediction interface (`lobster_replay/proceeds_forecaster.py`)

```python
from lobster_replay.proceeds_forecaster import LGBMProceedsForecaster, PersistenceForecaster
f = LGBMProceedsForecaster.load("models/proceeds_lgbm")
f.predict(obs, horizon=5, quantity=750)                  # dollars
f.predict_matrix(obs, horizons=[1, 5, 10], quantities=[0, 50, 100, 1500])   # (3, 4) dollars
```
* **Input.** `book` can be the simulator's `Observation` (its simulated bid book, including fractional
  sizes under ρ > 0), a `book.OrderBook`, or a raw LOBSTER row. No strategy, inventory, ρ or future data
  is needed.
* **Quantities.** q = 0 returns $0. Quantities between grid points are interpolated linearly in dollars,
  including between 0 and 100 shares.
* **Out of range.** h outside {1, …, 10}, non-integer h, q < 0 and q > 1,500 raise `ValueError`.
* **Unfillable quantities.** A grid quantity that the *current* book cannot fill has no persistence base
  and returns NaN. This can happen in a heavily depleted simulated book.

## Computational cost (8-core laptop)

| Step | Time |
|---|---|
| Load and label 3 days | 0.4 s |
| Gather the training matrix | 1 s |
| Fit one configuration | 9–17 s |
| Final refit (2.38 M rows) | 3 s |
| Predict the full validation day (2.97 M rows) | 1 s |
| `predict_matrix`, one book, 10 × 15 grid | 0.39 ms (persistence 0.11 ms) |

The model file is 8 KB.

## Tests

`tests/test_proceeds_forecaster.py` has 10 tests covering:
* feature price units (bps of the best bid; no absolute prices),
* identical features from a raw row, an `OrderBook` and an `Observation`,
* fractional and missing levels,
* the current cost equalling the persistence target,
* exact t + h label alignment and partial-fill exclusion on a synthetic day,
* dollar output, interpolation and zero,
* rejection of extrapolation,
* persistence proceeds,
* a residual model with zero correction equalling persistence,
* a save/load round trip.

The full suite passes (71 tests). The simulator and TWAP code are unchanged.

## Limitations and what this suggests

* **One validation day** (2019-07-30, the lowest-volatility development day) and two training days, one
  of them right after earnings. Day-to-day differences are larger than any signal found.
* **Snapshot features only.** Phase 1 showed that liquidity-cost *changes* revert at lag 1 s
  (autocorrelation ≈ −0.35). A snapshot cannot see that. Lagged book and order-flow features (recent
  changes in cost and depth, trade and cancel counts) are the natural next blocks for
  `features.SNAPSHOT_BLOCKS`.
* **The target mixes price and liquidity.** Its error is dominated by the mid move, about 3–6× the
  liquidity part. A liquidity-only target (cost against the mid at t + h) is where a model has the most
  room, and is planned separately.
* **Using the forecaster now.** Until a richer model beats persistence on validation, execution
  algorithms should treat this forecaster as persistence, which it effectively is.
