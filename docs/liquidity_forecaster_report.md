# Liquidity-only forecaster (depth-consumption cost)

Reproduce (after `build_forecast_dataset.py` and `build_temporal_dataset.py`):
```
python train_liquidity_forecaster.py     # ~8.7 min on 8 cores, peak ~3.2 GB RAM
```
Outputs go to `outputs/liquidity_forecaster/` (CSV/JSON, `plots/`) and `models/liquidity_*`. The joint
forecasters (`models/proceeds_lgbm*`, `models/temporal_*`) and their outputs are only read, as comparison
baselines.

## Result in one paragraph

Unlike the joint-proceeds target, the liquidity target **is predictable**, and the gain is consistent across
development days.
* **Liquidity forecast.** Every model cuts the RMSE of the future depth cost by 21–22 % and the MAE by 15 %
  relative to persistence on the validation day. The correlation of the predicted change with the actual
  change is 0.63 (R² 0.39).
* **Leave-one-day-out.** The liquidity RMSE gain is 19–25 % on each of the three days.
* **Which model.** Temporal features add little over snapshot features (+0.7 point RMSE). Event features add
  nothing. The ridge model matches LightGBM.
* **Reconstructed proceeds** hold the best bid at its time-t value, so they still carry the unpredicted
  price move. That caps the benefit:
  * RMSE improves by 0.41–0.50 % over proceeds persistence, which beats every joint forecaster
    (0.03–0.33 %).
  * MAE gets worse by 1.2–1.6 %.
  * The RMSE gain is **not** consistent across days: it is negative when 2019-03-27 is held out.
* **Curve shape.** Ridge curves are increasing and concave. LightGBM curves are increasing but violate
  concavity materially, with violations up to 14 ¢ per share.

## Target (`lobster_replay/liquidity_forecaster.py`)

```
depth_cost_t(q) = 1e4 * (1 - R_t(q) / (q * best_bid_t))        >= 0; zero when q fits in the best bid; excludes the spread
label           = depth_cost_{t+h}(q), from the book and the best bid at t + h    (labels only)
prediction      = max(0, depth_cost_t(q) + correction(features at t))             (persistence base, squared error)
proceeds_hat    = q * best_bid_t * (1 - prediction / 1e4)                         (best bid held at t)
```
* **Future bid.** The future best bid enters only the labels. No feature uses anything after t, and a test
  checks that changing future rows leaves every feature unchanged while the labels change.
* **Persistence.** Liquidity persistence reconstructs exactly the current proceeds R_t(q), so it is also
  the joint models' proceeds persistence (checked numerically).

## Setup

| | |
|---|---|
| Split | train 2019-01-30 and 2019-03-27; validate 2019-07-30; refit on all three; test days never loaded |
| Grid | h = 1…10 s; q = 50, 75, 80, 90, 100, 125, 150, 200, 300, …, 1,500 (21 sizes) |
| Eligible | future sale fully fillable and current sale fillable: 4,158,210 validation examples (21 sizes); 2,970,150 on the 15 sizes shared with the joint models |
| Exclusions | 1,020 labels on 2019-01-30 (q ≥ 600, at most 0.1 % per (h, q)); none on the other two days. Small sizes are never excluded. Per-(h, q) table: `exclusions.csv` |
| Features | the existing snapshot (55), temporal (99), cost-change (4) and event (56) blocks. Feature-set sizes with the 3 request features: ridge 106, LightGBM 58 / 161 / 217. The cost-change features are now changes in the **depth** cost of the requested q |
| Sampling | 24 of the 210 (h, q) pairs per training snapshot (950 k rows); 10 per validation snapshot for early stopping |
| LightGBM | the leaves and minimum leaf sizes already chosen for the joint models (31/500, 63/1000, 127/1000); only the number of rounds was early-stopped on the validation day, giving 63, 128 and 63. Ridge α = 0.01 from the closed-form sweep |
| Scale | 36 % of eligible depth costs are exactly zero (89 % at q = 50, 0.5 % at q = 1,500) |

## 1. Liquidity forecasting accuracy (validation, all 4,158,210 examples)

| Model | MAE bps | RMSE bps | MAE impr. | RMSE impr. | Direction (non-ties) | R² of change | corr |
|---|---|---|---|---|---|---|---|
| Persistence | 0.1725 | 0.2622 | — | — | 0.503 | — | — |
| Ridge, temporal | 0.1464 | 0.2049 | 15.2 % | 21.8 % | 0.740 | 0.389 | 0.627 |
| LightGBM, snapshot | 0.1474 | 0.2064 | 14.6 % | 21.3 % | 0.738 | 0.381 | 0.618 |
| LightGBM, snapshot + temporal | 0.1458 | 0.2045 | **15.5 %** | **22.0 %** | 0.742 | 0.392 | 0.627 |
| LightGBM, + events | 0.1459 | 0.2047 | 15.4 % | 21.9 % | 0.744 | 0.391 | 0.626 |

* **Direction.** The share of examples whose depth cost changes at all is 72 %; 28 % are exact ties.
  "Direction" is the accuracy of predicting whether the cost goes up or down among the non-ties. The
  majority class gives 0.503.
* **Calibration.** The slope of the actual on the predicted change is 0.94–1.00 (plot 4), so predicted
  changes are well scaled.
* **Per horizon** (plot 1): RMSE improvement rises from 10–13 % at h = 1 to 24–25 % at h = 10. MAE improvement
  is negative at h = 1 (−3 % ridge, −5 to −10 % LightGBM) and +6 to +21 % for h ≥ 2. At h = 1, persistence is
  exact for most examples, and any adjustment costs MAE.
* **Per quantity** (plots 2 and 3): the RMSE improvement is 18–26 % at every size, peaking around q = 125–150.
  The MAE improvement is weakest for q ≤ 200 (LightGBM from −4 % to +11 %; ridge −2 % to −6 % for
  q = 50–125). Those sizes sit near the best-bid size, where the cost jumps between zero and positive. It is
  15–19 % for q ≥ 400.
* **Which features matter.**
  * The temporal gain over snapshot is small, and the event features add nothing.
  * The cost-change features carry about a third of the LightGBM gain.
  * The event block gets 3 % of the gain.

## 2. Reconstructed execution proceeds (best bid held at t)

Errors are in dollars of proceeds against the realised R_{t+h}(q). Joint-forecaster rows use the 15 shared
sizes and the identical 2,970,150 examples.

| Model | MAE $ | RMSE $ | MAE impr. | RMSE impr. |
|---|---|---|---|---|
| Proceeds persistence | 12.80 | 21.21 | — | — |
| Liquidity, ridge | 12.96 | 21.12 | −1.28 % | +0.46 % |
| Liquidity, LightGBM snapshot | 13.00 | 21.12 | −1.56 % | +0.47 % |
| Liquidity, LightGBM snap + temporal | 13.00 | 21.13 | −1.58 % | +0.41 % |
| Liquidity, LightGBM + events | 12.95 | 21.11 | −1.22 % | **+0.51 %** |
| Joint, snapshot LightGBM | 12.80 | 21.21 | −0.07 % | +0.03 % |
| Joint, ridge temporal | 12.81 | 21.14 | −0.09 % | +0.33 % |
| Joint, LightGBM snap + temporal | 12.81 | 21.20 | −0.09 % | +0.05 % |
| Joint, LightGBM + events | 12.80 | 21.20 | −0.01 % | +0.06 % |

* **Per horizon** (plot 5): the liquidity RMSE gain is −1.8 % at h = 1, near zero at h = 3, and +0.55 to +0.7 %
  for h ≥ 6, against the joint models' 0.0–0.5 %. The MAE is worse at every horizon, by 11–16 % at h = 1, and
  converges towards zero by h = 8–10.
* **Per quantity:** the RMSE gain rises from about 0 at q ≤ 200 to +0.5 % at q ≥ 1,000, clearly above the
  joint models. The MAE is worse at every size, by 0.7–2.2 %.
* **The price move caps everything.** Splitting by whether the best bid moved over the horizon
  (`val_proc_recon_21q_by_bid_move.csv`):

| Subset (share) | Persistence RMSE $ | Liquidity RMSE impr. (ridge … + events) | Liquidity MAE impr. |
|---|---|---|---|
| Best bid unchanged (32.6 %) | 4.24 | +8.9 % … +10.2 % | −0.5 % to −4.2 % |
| Best bid moved (67.4 %) | 21.69 | +0.3 % | −1.3 % to −1.4 % |

  When the bid does not move, the reconstruction error is purely liquidity and RMSE improves by 8–10 %.
  When it moves, the error is dominated by the price move that this model deliberately does not forecast.
  Persistence is exactly right for many unchanged-book examples, so small adjustments cost MAE there even
  as they reduce the large errors.

## 3. Leave-one-day-out (fixed hyper-parameters and rounds)

| Model | RMSE impr. (liquidity), held out 01-30 / 03-27 / 07-30 | Reconstructed-proceeds RMSE impr. | Reconstructed-proceeds MAE impr. |
|---|---|---|---|
| Ridge | 23.7 / 24.3 / 21.9 % | +0.09 / **−0.19** / +0.46 % | −0.87 / −0.61 / −1.26 % |
| LightGBM, snapshot | 19.4 / 22.8 / 21.3 % | +0.05 / −0.13 / +0.45 % | −1.08 / −0.42 / −1.55 % |
| LightGBM, snap + temporal | 21.4 / 24.5 / 22.1 % | −0.00 / −0.22 / +0.40 % | −0.97 / −0.59 / −1.61 % |
| LightGBM, + events | 21.1 / 24.4 / 21.9 % | +0.05 / −0.17 / +0.48 % | −0.85 / −0.52 / −1.29 % |

* **Liquidity gains are consistent:** 19–25 % RMSE and 15–19 % MAE on every held-out day, and the correlation
  with the actual change is 0.60–0.66 on each. Snapshot-only LightGBM is about 2 RMSE points behind the
  temporal LightGBM models on the two earlier days, and 0.8 behind on 2019-07-30.
* **Reconstructed-proceeds gains are not consistent:** they are positive on 01-30 and 07-30 and negative on
  03-27, and the MAE is worse on every fold. A liquidity forecast alone does not make a reliable proceeds
  forecast.

## Curve shape (validation, before any correction)

Reconstructed R̂(q), with R̂(0) = 0, over 198,010 curves of 21 segments:

| Model | Non-increasing segments | Concavity violations, share of pairs: 0 tol / ≥ 0.01 ¢ / ≥ 1 ¢ | Curves with a ≥ 1 ¢ violation | Max violation |
|---|---|---|---|---|
| Ridge | 0 | 0.4 % / 0 / 0 | 0 | < 1e-9 ¢/share |
| LightGBM, snapshot | 0 | 32.7 % / 24.5 % / 1.25 % | 23.4 % | 10.7 ¢/share |
| LightGBM, snap + temporal | 0 | 29.2 % / 22.6 % / 0.47 % | 9.1 % | 13.1 ¢/share |
| LightGBM, + events | 0 | 30.3 % / 23.9 % / 0.43 % | 8.4 % | 14.0 ¢/share |
| Persistence | 0 | 24.6 % / 0 / 0 | 0 | rounding only |

* **Increasing:** all models, always.
* **Concave:** ridge yes. LightGBM trains each (h, q) independently, so neighbouring sizes get independent
  corrections. The violations are spread over the whole curve (7–54 % of pairs per segment) and are not
  an artefact of the small quantity steps. Realised curves have zero violations.
* **Before any optimiser uses LightGBM curves,** they need a concave projection. That was not applied here,
  as specified.

## Non-negativity, unavailable quantities, depleted books

* **Non-negative cost.** Predictions are clipped at zero, so proceeds never exceed q × best bid. The share
  clipped is 2.7 % (ridge) and 0.2–0.9 % (LightGBM) of eligible validation predictions, against 36 % of
  actual costs that are exactly zero. Training is unclipped squared error. Metrics are computed on the
  clipped predictions. The live check found no negative cost.
* **Unavailable quantities.** A grid size that the **current** book cannot fill has no persistence base. Its
  prediction is NaN, and any interpolated dollar value that depends on it is NaN too. Nothing is replaced
  by zero.
* **Interpolation.** A requested quantity between a fillable grid size and an unfillable one is also NaN,
  even if the request itself is fillable. The forecaster does not guess. A book with no bid raises
  `ValueError`.
* **Training and evaluation.** Only fully fillable future sales are labelled. The eligible set also needs a
  fillable current book. On the validation day no example is excluded for either reason.

## Persistence base: verified

| Check | Result |
|---|---|
| Validation: LightGBM's own l2 vs recomputed `cur + trees` | identical for all three models (e.g. 0.042008 vs 0.042008; without the base: 0.28) |
| Saved models, reloaded and run through the live interface, 40 snapshots × 10 × 21 | max difference from offline predictions $0 for all four models (omitting the base would change them by up to $31–34) |
| Final refit: dataset `init_score` equals the current depth cost | true for all three LightGBM models |
| Final refit: in-sample MSE vs persistence | 0.054, 0.050, 0.052 vs 0.092 |
| Reloaded final model vs in-memory model | max difference 0 bps |

## Interface

```python
from lobster_replay.liquidity_forecaster import LiquidityForecaster
from lobster_replay.temporal_forecaster import BookHistory
f = LiquidityForecaster.load("models/liquidity_lgbm_snap_temporal")    # final model, refit on 3 days
hist = BookHistory.from_day("2019-07-30", t=40000)        # or push 31 consecutive one-second books
f.predict(hist, horizon=5, quantity=90)                    # dollars
f.predict_matrix(hist, horizons=[1, 5, 10], quantities=[0, 50, 80, 150, 750])   # (3, 5) dollars
```
* **Same rules as before:** `predict` and `predict_matrix` return dollar proceeds. q = 0 gives $0, quantities
  are linearly interpolated (including 0 to 50), and h or q outside the grid raises `ValueError`.
* **Snapshot-only model** (`liquidity_lgbm_snapshot`) also accepts a single book: an `Observation`,
  `OrderBook` or raw row. Models with temporal or event blocks need a `BookHistory`.
* **Latency**, 10 × 21 grid: ridge 1.5 ms, snapshot LightGBM 1.1 ms, snap + temporal 4.4 ms, + events 3.8 ms.
  Model directories are 36 KB (ridge), 207 KB and 0.8 MB (LightGBM).
* **Liquidity persistence** is available as `LiquidityPersistence`, with NaN for unfillable sizes.

## Saved models

| Directory | Contents |
|---|---|
| `models/liquidity_ridge_temporal`, `…_train2days` | ridge (final, validation) |
| `models/liquidity_lgbm_snapshot`, `…_train2days` | LightGBM, snapshot |
| `models/liquidity_lgbm_snap_temporal`, `…_train2days` | LightGBM, snapshot + temporal |
| `models/liquidity_lgbm_snap_temporal_event`, `…_train2days` | LightGBM, + events |

## Plots (`outputs/liquidity_forecaster/plots/`)

1. Liquidity MAE and RMSE vs horizon
2. Liquidity error vs quantity (MAE, RMSE, improvement)
3. Heatmap of improvement over liquidity persistence (best model: LightGBM snapshot + temporal)
4. Predicted vs actual changes in liquidity cost (two models, plus calibration of all)
5. Reconstructed proceeds errors vs the joint forecasters and persistence
6. Leave-one-day-out: liquidity and reconstructed proceeds
7. Feature importance (extra)

## Tests

`tests/test_liquidity_forecaster.py` has 11 tests:
* the grid and the target definition (zero in the best bid, spread excluded),
* labels at exactly t + h with the future best bid, and partial exclusion,
* no feature depends on the future,
* zero correction equals persistence and the reconstruction formula,
* clipping at zero,
* NaN, not zero, for unfillable sizes,
* interface rules,
* live features equal training rows for all three feature sets, and
* save/load for ridge and LightGBM.

The full suite, with the oracle experiment's tests, passes (167).

## Conclusions

* **What was achieved.** The part of future execution cost that depends on liquidity, rather than price,
  can be forecast: about 22 % lower RMSE than persistence, stable across days, with calibrated changes. Ridge
  on temporal features is as good as LightGBM and is the only one with concave curves.
* **What has not been achieved.** A reliable proceeds forecast. Holding the bid fixed leaves the price move
  in the error. The proceeds RMSE gain is under 0.6 %, absent on one development day, and MAE gets worse.
* **Use.** For an execution algorithm that needs the depth cost of its child orders, the liquidity forecast
  is usable. Use ridge, or project the LightGBM curves onto concave ones first. For absolute proceeds, keep
  persistence.
* **Not done, as requested:** execution algorithms, a concave projection, price forecasting.
