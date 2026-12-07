# Phase 1: execution forecasting targets (AAPL, Nasdaq ITCH)

Reproduce: `python run_phase1.py` (≈30 s). Tables and plots go to `outputs/phase1/`, and the
processed curves to `data/processed/aapl_curves/` (both git-ignored).

**Split.** Development days are 2019-01-30, 2019-03-27 and 2019-07-30. Holdout days are 2019-10-30 and
2020-01-30. The holdout days went through data-quality inspection and curve construction only. Every
exploratory, execution and persistence result below uses the development days. The holdout analysis
(`--split holdout`) is to be run only at final evaluation.

**Window.** Statistics use decision times from 10:00 to 15:30 (the simulator's start windows). Targets at
t + h may extend to 15:30:10. Intraday plots cover the full 09:30–16:00 session.

## 1. Data inspection (all five days)

| | 01-30-19 | 03-27-19 | 07-30-19 | 10-30-19 | 01-30-20 |
|---|---|---|---|---|---|
| events (rows) | 1,123,641 | 1,609,679 | 1,047,510 | 538,570 | 1,476,441 |
| events / s | 48 | 69 | 45 | 23 | 63 |
| median inter-event gap | 0.19 ms | 0.08 ms | 0.13 ms | 0.48 ms | 0.26 ms |
| longest gap | 2.4 s | 2.0 s | 4.2 s | 5.0 s | 2.5 s |
| session seconds with no event | 48 | 14 | 232 | 392 | 43 |
| bid range | $160.23–166.13 | $186.54–189.75 | $207.31–210.16 | $241.21–245.28 | $318.75–324.04 |

* **Columns.** The message file has `time, event_type, order_id, size, price, direction`. The orderbook file
  has 10 levels × (ask price, ask size, bid price, bid size).
* **Timestamps.** Seconds after midnight with 9 decimals (nanosecond resolution). Sampling is
  event-driven, not regular. 2–6 % of events share a timestamp with the previous event.
* **Units.** Raw prices are integer dollars × 10,000. The tick and minimum level spacing are $0.01.
  Sizes are shares. All processed outputs are in dollars and shares.
* **Order flow.** Individual events are available with order IDs. Type counts: submissions
  (type 1) 48–50 %, deletions (type 3) 41–46 %, visible executions (type 4) 3.4–8.9 %, hidden executions
  (type 5) 0.4–2.3 %, partial cancels (type 2) under 1 %. As in LOBSTER's 10-level files, events outside
  the top 10 levels are not recorded. This matters for a Queue-Reactive Model calibration.
* **Quality.** No NaNs, halts, crossed or locked books, empty sides, or price-priority violations on any
  day. All 10 bid and ask levels are occupied in every row. Coverage runs from 09:30:00.0 to 15:59:59.99.
* **1-second grid.** 23,400 rows per day (09:30:01–16:00:00). Each row is the last book at or before t.
  The book is a median 0.05–0.11 s old, 99th percentile ≤ 1.2 s, maximum 4.0 s.

## 2–3. Construction (`lobster_replay/targets.py`)

* `build_curves`: one row per second with the mid, best bid and ask, depth_L and notional_L
  (L = 1, 3, 5, 10), and R(q), F(q) and levels touched for q = 100 … 1500. The sweep is vectorised
  (`sweep_curves`) and checked against the simulator's own `sweep_sell` on random books.
  The output is about 2 MB of zstd Parquet per day, 60 columns.
* Cost is `(mid·F − R)/(mid·F)·1e4` bps, computed on the filled quantity. Partial fills are kept as
  F < q with `full = False`.
* Targets are computed on demand and never stored: `make_targets(day, h)`. `future_index` matches the
  row whose time is exactly t + h within the same day. Missing rows and the end of the day give NaN.
  A multi-day frame is rejected.
* **Price vs liquidity are separable.** Cost of selling at t + h, measured against mid_t, splits exactly
  into `price_part = (mid_t − mid_{t+h})/mid_t` and
  `liquidity_part = (mid_{t+h}/mid_t)·cost_{t+h}`, the cost against its own mid. Both are returned.

## 4. Exploratory analysis (development days, pooled unless stated)

**A. Liquidity.** Median bid depth is 220 shares at level 1, 1,401 at levels 1–3, 2,925 at levels 1–5
and 7,171 at levels 1–10. The 10th–90th percentile range for levels 1–10 is 4,365–9,928 shares. Median
displayed 10-level notional is $1.3 M. 2019-07-30 is the thinnest day (median 10-level depth 4,897).
Depth is flat intraday after 10:00 and spikes just before 16:00 as orders arrive for the closing cross.
The spread is 1–3 cents.

**B. Execution.** The 10 displayed levels absorb these sizes almost always: P(full fill) = 1 for
q ≤ 500 and 0.9997 at q = 1,500 (pooled). Partial fills occur only on 2019-01-30, from q = 600, in
at most 0.1 % of seconds (at q = 1,500). Mean cost rises from 0.57 bps (q = 100) to 0.84 (500), 1.10 (1,000) and 1.32 (1,500). The
99th percentile at q = 1,500 is 2.4 bps. The half-spread is 93 % of the cost at q = 100 and 40 % at q = 1,500. The
fraction of sales that sweep beyond the best bid is 9 % (q = 100), 58 % (300), 81 % (500), 97 % (1,000)
and 99 % (1,500).

**C. Temporal predictability.**
* Depth and cost levels are persistent but not strongly so. Lag-1 autocorrelation is 0.33–0.63 for
  level-1 depth, 0.82–0.93 for 10-level depth, and 0.34–0.69 for cost (q = 100–1,500). The 60-s
  autocorrelation is below 0.3.
* One-second *changes* in depth and cost have a lag-1 autocorrelation of about −0.35 and roughly zero
  afterwards. Liquidity shocks partly revert within a second, so a forecast beyond persistence is
  plausible.
* One-second mid changes have autocorrelation ≈ 0 (|ρ| < 0.04), so price direction shows no linear
  predictability from its own history. |Δmid| has autocorrelation 0.10–0.18 at lag 1 that decays
  slowly: volatility clusters, direction does not.
* At h = 1 s the mid is unchanged 30–52 % of the time. At h = 10 s the standard deviation of the mid
  change is 1.4–3.1 bps.

**D. Value of waiting** (both sales fully filled, bps of mid_t, positive means waiting was better).
* The mean benefit is +0.006 (h = 1) to +0.06 bps (h = 10) and is essentially the same for every q. It
  is the average upward drift of the mid, mostly from 2019-01-30, the day after earnings
  (+0.15 bps at h = 10). 2019-03-27 is ≈ 0.
* The liquidity part averages ≤ 0.001 bps. On average, waiting changes the price, not the cost.
* The standard deviation (0.8 bps at h = 1, 2.5 bps at h = 10) is 10–40 times the mean.
  P(improve) / P(same) / P(worse) at h = 1 is 0.28 / 0.48 / 0.24 for q = 100 and 0.47 / 0.11 / 0.42
  for q = 1,500. Ties are common for small q.
* For these quantities, waiting almost never changes how much can be filled:
  P(full now, partial later) ≤ 0.0003.
* These are retrospective descriptions, not a strategy.

## 5. Persistence baseline ("the book at t + h equals the book at t"), pooled development days

| target | h = 1 | h = 2 | h = 5 | h = 10 |
|---|---|---|---|---|
| mid, MAE / RMSE (bps) | 0.44 / 0.75 | 0.69 / 1.07 | 1.19 / 1.73 | 1.77 / 2.50 |
| depth L1, RMSE (shares; mean 325) | 460 | 528 | 623 | 648 |
| depth L1–10, RMSE (shares; mean 7,236) | 1,207 | 1,539 | 1,854 | 2,000 |
| liquidity cost q=500, RMSE (bps) | 0.29 | 0.33 | 0.36 | 0.37 |
| liquidity cost q=1500, RMSE (bps) | 0.31 | 0.36 | 0.41 | 0.43 |
| cost vs mid_t q=1500, RMSE (bps) | 0.79 | 1.11 | 1.77 | 2.53 |
| F(1500), MAE (shares) | 0.13 | 0.17 | 0.23 | 0.29 |

Full tables by q and h are in `outputs/phase1/dev/P_persistence.csv`. The cost measured against mid_t is
dominated by price movement: its RMSE is the same for every q and 3–6× the liquidity-only RMSE.
Level-1 depth is nearly unforecastable by persistence, with RMSE above its mean. The F and full-fill
targets are degenerate for q ≤ 1,500: the misclassification rate is ≤ 0.05 %.

## 6. Validation

There are 7 new tests in `tests/test_targets.py`, covering:
* a revenue sweep worked by hand,
* agreement with `sweep_sell` on 200 random books,
* partial-fill cost on the filled quantity, and dollar units,
* the grid using the last snapshot at or before t, matching `latest_snapshot_index`,
* exact t + h alignment across gaps and the end of the day,
* the exact price + liquidity decomposition,
* rejection of multi-day frames.

The full suite passes (61 tests). The simulator code is unchanged.

## 7. What looks most interesting for forecasting

1. **Liquidity cost at h = 2–10 s for q = 500–1,500.**
   * The persistence error is 0.33–0.43 bps, against mean costs of 0.8–1.3 bps.
   * Cost changes have a clear mean-reversion signature (lag-1 autocorrelation ≈ −0.35).
   * The persistence error grows from h = 1 to h = 5 and then levels off, so h ≈ 3–10 s is where a model
     can most plausibly add value.
2. **Depth at levels 1–3 and 1–5**, which feeds the liquidity cost. It is far less persistent than
   10-level depth and has large persistence errors.
3. **Price as risk, not direction.**
   * Mid changes are 3–6× larger than liquidity-cost changes and set the value of waiting.
   * Their own history gives no linear directional signal.
   * Volatility (|Δmid|) clusters, so forecasting the variance of the mid change is likely more useful
     than forecasting its sign.
   * Any directional model must beat P(improve) ≈ 0.5 with ties handled explicitly. Order-flow features
     such as imbalance and the event stream, not yet examined, are the natural candidates.
4. **Larger quantities are needed for fill targets.** With q ≤ 1,500 the 10-level book (median 7,171
   shares) almost never runs out, so F(q) and the full-fill indicator carry no signal. Add q from about
   2,000 to 15,000 (around the 10th–90th percentile of 10-level depth and beyond), or express q relative
   to current depth.

Caveats: 3 development days (2 of them next to earnings releases) and 1-second sampling are a small,
heterogeneous sample, and observations within a day are autocorrelated. Inference should be at the day
level. Quantities and horizons should be chosen from the development days only, before the holdout days
are analysed.
