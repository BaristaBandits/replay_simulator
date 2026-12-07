# Forecast-driven execution vs TWAP — validation-day report

Validation day 2019-07-30 only (the two held-out test days were never loaded). rho = 0, T = 10 s, dt = 1 s,
N = 800…1500 (step 100), 331 start windows (10:00–15:30, 60 s apart) → 2,648 identical (N, window) pairs per
strategy, 29,128 trajectories in total. Learned forecasters are the temporal ridge models trained on the first two
development days only (the guard in `exec_forecasters.py` refuses any other model). The simulator, TWAP, oracle and
trained models are unchanged. The oracle is perfect foresight and **non-causal**; it is a reference, not a strategy.

## Answer

**Forecasting the book does not give a meaningful improvement over TWAP at rho = 0 on this day.** The best
causal policy (MPC + joint ridge) earns **+0.042 bps (+$1.02) per order** over TWAP (95% block-bootstrap CI
[+0.022, +0.059] bps), winning in 48.7% of windows and losing in 47.7%. That is about **7.6% of the oracle's
aggregate improvement** (oracle: +0.567 bps, +$13.44 per order). The liquidity-only forecaster is *worse* than
TWAP (MPC: −0.033 bps, CI [−0.052, −0.015]); greedy is worse than TWAP with every forecaster (−0.12 to −0.18 bps).
Differences are a few hundredths of a basis point on a ~$250k order, which is far below any realistic cost; the
sign of the joint-ridge gain is statistically distinguishable from zero but economically negligible, and it comes
from one day only.

| strategy (all N pooled) | extra $ / order | extra bps | 95% CI (bps) | % windows better / equal / worse | oracle captured |
|---|---|---|---|---|---|
| oracle (non-causal) | +13.44 | +0.567 | [0.540, 0.592] | 96.0 / 4.0 / 0.0 | 100% |
| greedy + persistence | −2.97 | −0.118 | [−0.138, −0.100] | 36.6 / 2.0 / 61.4 | −22.1% |
| greedy + joint | −4.15 | −0.167 | [−0.194, −0.142] | 34.4 / 1.6 / 64.0 | −30.9% |
| greedy + liquidity | −4.47 | −0.180 | [−0.208, −0.155] | 35.3 / 1.4 / 63.3 | −33.3% |
| rollout + persistence | 0 | 0 | – | 0 / 100 / 0 | 0% |
| rollout + joint | +0.76 | +0.031 | [0.011, 0.049] | 47.5 / 3.7 / 48.7 | 5.7% |
| rollout + liquidity | −0.95 | −0.043 | [−0.064, −0.022] | 46.0 / 3.1 / 50.8 | −7.1% |
| MPC + persistence | 0 | 0 | – | 0 / 100 / 0 | 0% |
| MPC + joint | +1.02 | +0.042 | [0.022, 0.059] | 48.7 / 3.6 / 47.7 | 7.6% |
| MPC + liquidity | −0.76 | −0.033 | [−0.052, −0.015] | 45.7 / 3.2 / 51.1 | −5.6% |

Oracle capture = Σ extra $ of the strategy / Σ extra $ of the oracle over the same windows (ratio of aggregates,
not an average of ratios). Per-N values are in `results/oracle_capture.csv`; for MPC + joint it is 5.8% (N = 800)
rising to ~8% (N ≥ 1000). Gains in dollars grow slowly with N (MPC + joint: $0.60 → $1.30) while bps stay flat.

**Value of the learned forecaster over the same algorithm with persistence** (`paired_vs_persistence.csv`):
joint ridge adds +0.031 bps (rollout) and +0.042 bps (MPC) but *subtracts* 0.048 bps under greedy; liquidity ridge
subtracts 0.043 / 0.033 / 0.062 bps under rollout / MPC / greedy. All six intervals exclude zero.

Possible reasons the liquidity model loses while the joint model gains slightly (not tested separately): the liquidity reconstruction holds the best
bid fixed at its current value, so it carries no price-movement information at all, and its depth-cost
predictions alone do not beat the persistence assumption; MPC + liquidity sells less beyond the best bid (0.6% of
shares vs 9.1% for TWAP) but gives up price. A plausible (untested) explanation for the joint model's small gain is that it also carries some short-term price information.

## Structural checks that hold in the results

* Persistence + rollout and persistence + MPC reproduce TWAP **exactly** in all 2,648 pairs (max |Δ$| = 0): with a
  concave, time-invariant forecast TWAP is a (tied) optimum and the tie-break prefers the TWAP quantity.
* Persistence + greedy front-loads (mean first child 469 of N = 1200 vs TWAP 120) and loses, because it sells the remainder next second at the current book's prices.
* The oracle is ≥ every fully completed strategy in every window (0 violations).
* Our TWAP and oracle reproduce `experiments/oracle/results/paired_windows.csv.gz` for this day to 0.0 $.

## Verification

Run on the full experiment (`results/run_meta.json`): inventory conservation error 0; proceeds accounting vs
child fills max error 2.3e-10 $; terminal request equals remaining inventory at every final decision (0
violations); identical windows for every strategy; zero reads of any snapshot later than the last decision time
(`CausalHistory.max_time_read`). `test_exec_forecast.py` (232 tests) covers: both optimisers vs exhaustive
search on random forecasts with NaNs, odd inventories and grids 1–3; TWAP optimality under exact persistence
(rounding, non-unique optima); K = 2 coincidence; tie-breaking; NaN fallback logging; partial fills; terminal
liquidation; determinism; causal history (future rows cannot affect features, equals `BookHistory`, equals
`model.predict_matrix`, refusal of the all-days models). Whole suite: 399 passed.

## Conventions

* **Candidate actions:** 0, every multiple of 10 up to min(x, visible depth), the current TWAP quantity ceil(x/K),
  and x if depth allows. Forecasts are interpolated linearly in dollars with (0, $0) anchored, no extrapolation.
* **Tie-breaking:** objective values within 1e-10·|best| + 1e-9 dollars are ties; choose the quantity closest to
  the current TWAP quantity ceil(x/K), then the smaller one. Persistence policies have on average 20–29 tied
  optima; the joint model almost never ties (≈1.0), the liquidity model 2–5.
* **MPC:** exact DP on the 10-share lattice; the final future stage absorbs any non-multiple remainder, so odd
  inventories are handled exactly. No concavity assumption was used (verified against brute force instead).
* **Replanning:** only the current action is executed; remaining inventory is the actual one.
* **Last instant:** all remaining inventory is requested.
* **NaN rules:** (a) quantity not fillable in the current book → forecasted action excluded; (b) fillable now but
  forecast NaN → exact current proceeds (documented persistence fallback); (c) no feasible schedule → sell
  min(TWAP quantity, depth) and record. **In this experiment none of these ever triggered**: 0 unavailable
  cells out of ~10⁷ forecast cells, 0 fallbacks, 0 excluded candidates, 0 no-feasible decisions (visible depth
  always far exceeds N). The logic is exercised by unit tests only.
* All orders complete in all windows for all strategies (completion rate 100%, unfilled 0), so raw proceeds are
  comparable and no incomplete-order treatment was needed.

## Behaviour

Mean child quantity at N = 1200 by decision instant (full table: `child_quantity_by_instant.csv`):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| TWAP | 120 | 120 | 120 | 120 | 120 | 120 | 120 | 120 | 120 | 120 |
| greedy + persistence | 469 | 240 | 135 | 87 | 63 | 49 | 41 | 39 | 38 | 38 |
| MPC + joint | 209 | 171 | 158 | 151 | 118 | 107 | 99 | 69 | 58 | 60 |
| MPC + liquidity | 294 | 258 | 200 | 142 | 110 | 77 | 52 | 31 | 22 | 15 |

Learned policies front-load and finish early: inventory is exhausted before the last instant in 24–54% of
decision logs (so fewer optimisation calls than persistence policies). Fraction of shares sold beyond the best bid:
TWAP 9.1%, MPC + joint 3.4%, MPC + liquidity 0.6%, greedy 22–28%, oracle 23.4%.

## Latency (per decision, single core, Python/NumPy)

| | forecast interpolation | optimisation | total |
|---|---|---|---|
| greedy | 0.27 ms | 0.14 ms | 0.42 ms |
| rollout | 0.15 ms | 0.32 ms | 0.47 ms |
| MPC | 0.09–0.13 ms | 0.8 ms (p95 1.9 ms) | 0.9 ms |

Ridge forecast computation (uncached, once per decision time): 1.95 ms (joint), 2.03 ms (liquidity). Caching per
decision time is valid only at rho = 0. All latencies are far below the 1 s decision interval.

## Caveats

* One validation day, ~331 overlapping-in-time windows per N (windows 60 s apart with 10 s horizons do not
  overlap in execution, but share the same day's regime). CIs use a block bootstrap (block 10) and are conditional
  on this day; the models were trained on 2019-01-30 and 2019-03-27, so this is out-of-sample but not out-of-regime.
* The N values are small relative to visible depth, so depth-cost forecasting has little to exploit; the headroom
  (oracle) is only ~0.57 bps.
* The oracle improvement is mostly price timing, which none of the causal forecasters predict well.
* Plot 8 selects windows by quantile of MPC + liquidity's gain (worst / median / best at N = 1200), so it is
  illustrative, not representative of typical behaviour.

## Files

`config.json`, `exec_forecasters.py`, `exec_policies.py`, `run_exec_experiment.py`, `test_exec_forecast.py`;
`results/` (trajectories, per-child decisions, per-decision policy logs, summary / paired / oracle-capture /
latency tables, `run_meta.json`); `plots/1…8` (plot 4 is one file per algorithm). Reproduce:
`python experiments/exec_forecast/run_exec_experiment.py --jobs 4` (≈1.5 min).

---

# Addendum: held-out test days (2019-10-30, 2020-01-30)

Run after the validation-day experiment with the **identical frozen pipeline**: same code, config, grid and models (trained on the first two development days only); nothing was retrained or tuned on these days. Outputs: `results_<day>/`, `plots_<day>/` (same 8 plots), logs `run_<day>.log`. Command: `run_exec_experiment.py --jobs 4 --day <day>`. Each day has 331 windows x 8 N = 2,648 pairs per strategy; all orders completed for all strategies. All structural checks pass on both days: inventory and proceeds accounting, terminal liquidation, no future snapshot read, oracle >= every strategy, persistence rollout/MPC == TWAP exactly.

Extra bps over TWAP (pooled over N; 95% block-bootstrap CI; % of oracle gain captured):

| strategy | validation 2019-07-30 | test 2019-10-30 | test 2020-01-30 |
|---|---|---|---|
| oracle (non-causal) | +0.567 | +0.556 [0.514, 0.598] | +1.025 [0.954, 1.103] |
| greedy + persistence | -0.118 | -0.204 | -0.239 |
| greedy + joint | -0.167 | -0.217 | -0.277 |
| greedy + liquidity | -0.180 | -0.172 | -0.239 |
| rollout + joint | +0.031 | +0.075 [0.061, 0.087] (13.6%) | +0.029 [0.013, 0.045] (3.0%) |
| rollout + liquidity | -0.043 | +0.028 [0.013, 0.044] (5.4%) | +0.008 [-0.012, 0.024] (1.0%) |
| MPC + joint | +0.042 | +0.073 [0.059, 0.087] (13.0%) | +0.019 [0.004, 0.035] (2.0%) |
| MPC + liquidity | -0.033 | +0.026 [0.011, 0.042] (4.9%) | +0.004 [-0.015, 0.020] (0.6%) |

In dollars, MPC + joint is +$1.99 and +$0.76 per order on the two test days; the oracle is +$15.29 and +$37.46.

Reading:
* **The conclusion holds out of sample, with the same ordering.** Greedy loses to TWAP on every day with every forecaster. Rollout and MPC with the joint ridge model are the only policies positive with a CI excluding zero on all three days, but the gains are tiny: 0.02-0.08 bps, 2-14% of the oracle's gain. Rollout and MPC are nearly interchangeable.
* **Joint vs liquidity:** on the validation day the liquidity model lost to persistence; on the test days it is slightly positive (2019-10-30) or indistinguishable from zero (2020-01-30). Its sign is therefore not stable across days; the joint model's is. Against the matching persistence policy, joint adds +0.019 to +0.075 bps under rollout/MPC; liquidity adds 0.026 (Oct), 0.004 (Jan, CI includes 0).
* **Day dependence:** the oracle's headroom is 1.8x larger on 2020-01-30 (+1.03 bps) yet the causal policies capture less of it (2-3%), i.e. the extra headroom is price-timing that the forecasters do not predict.
* **Fallback logic now fires**, unlike on the validation day: on 2019-10-30, 744 (greedy) to ~17,000 (MPC + joint) forecast cells (of order 1e7 for MPC) were unavailable for insufficient current depth, plus 3.4k interpolation fallbacks for MPC + joint; on 2020-01-30 up to ~23,000 and ~8.7k respectively; 0 decisions needed the no-feasible-schedule fallback. Counts per strategy are in `results_<day>/latency_and_fallbacks.csv`. Latency is unchanged (MPC ~1.1 ms per decision).
* Caveats: two additional days, one regime each; CIs are conditional on the day; none of the three days moves the economic conclusion (a few hundredths of a bp on a ~$250k order).
