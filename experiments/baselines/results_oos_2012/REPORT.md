# Out-of-period generalisation: LOBSTER AAPL 2012-06-21

The original LOBSTER AAPL sample day, seven years before the development data. **Nothing was retrained or tuned:**
the forecasters are the 2019 models trained on the first two development days, the baseline parameters are the fixed ones
(alpha = 0.25, kappa = 0.5/s), and the selected strategy (MPC + joint ridge) was chosen on 2019-07-30 (it was selected at
every rho). Same N = 800..1500, T = 10 s, dt = 1 s, the same 331 start windows (10:00-15:30, 60 s apart) for
rho = 0, 0.3, 0.5, 0.7, 1.

**This day is a stress test, not a replay of the 2019 setting.** Price about $580 (vs $210); median spread about 15 ticks
(vs 2-4); median visible depth over 10 levels about 1,300 shares (vs about 4,800); best-bid size about 100 shares.
Orders are therefore large relative to the visible book and some cannot complete. Improvements below use the parent
implementation shortfall (unsold shares valued at the terminal mid) and completion is reported separately.

## Results (mean extra $ vs TWAP per order, pooled over N, parent-IS based; CI = 95% block bootstrap)

| strategy | rho 0 | rho 0.3 | rho 0.5 | rho 0.7 | rho 1 |
|---|---|---|---|---|---|
| Immediate | -94.6 | -92.6 | -88.1 | -80.4 | -51.1 |
| Exp. front-loaded | -7.1 | -6.9 | -6.3 | -6.4 | -5.6 |
| Exp. back-loaded | -8.5 | -9.8 | -11.7 | -15.3 | -7.4 |
| U-shaped | -2.9 | -2.3 | -1.3 | -0.8 | +2.6 |
| Depth-adaptive TWAP | -0.1 | -0.7 | -1.6 | -2.2 | +3.7 |
| TWAP rollout + joint ridge | +2.0 | +1.8 | +0.5 | -0.5 | +5.4 |
| **MPC + joint ridge** | **+2.1** | **+1.9** | +0.4 | -0.4 | +4.9 |
| Persistence controls (rollout / MPC) | 0 | 0 | 0 | -0.4 | -0.8 |
| Oracle schedule (non-causal at rho 0) | +28.2 | +24.5 | +21.6 | +17.8 | +20.8 |

MPC + joint ridge vs TWAP in bps: rho 0 +0.029 [0.018, 0.040] (beats TWAP in 45.5% of windows); rho 0.3 +0.026
[0.015, 0.038]; rho 0.5 +0.006 [-0.008, 0.019]; rho 0.7 -0.008 [-0.029, 0.014]; rho 1 +0.065 [0.044, 0.087].
Paired improvement over the best no-forecast baseline, depth-adaptive TWAP: +0.029 [0.018, 0.040] (rho 0), +0.032
[0.017, 0.047] (0.3), +0.024 [0.006, 0.041] (0.5), +0.016 [-0.011, 0.043] (0.7), +0.014 [-0.005, 0.033] (1).

## Reading
* **What carries over:** at rho 0 and 0.3 the qualitative 2019 picture holds. MPC / rollout + joint ridge are the only
  strategies clearly above TWAP (about +$2, +0.03 bps), immediate execution is by far the worst (-$95), and the
  exponential and U-shaped schedules lose to TWAP. The edge over depth-adaptive TWAP is small but its CI excludes 0 for
  rho <= 0.5. The oracle's headroom (+$28 at rho 0) is larger than in 2019 (+$13-37), and the selected strategy captures
  about 7% of it at rho 0, similar to 2019-2020.
* **What does not carry over:** depth-adaptive TWAP is no longer better than TWAP (it is about equal at rho 0 and worse at
  rho 0.3-0.7); at rho 0.5 and 0.7 the forecast strategies' edge over TWAP disappears (CIs include 0).
* **rho = 1 needs care.** Everything beats TWAP there, but orders are incomplete: TWAP leaves 8.5% of orders unfilled,
  the selected strategy 15%, the other schedules 3-10%. Because unsold shares are valued at the terminal mid with no
  liquidation cost, the parent-IS gains at rho = 1 partly reflect leaving shares unsold, so they are not a clean
  improvement. Completion tables (`metrics_vs_twap.csv`, `pct_fully_completed`) show it. At rho <= 0.5, at least 98.7% of
  orders complete for every strategy.
* **The learned models do not transfer in accuracy.** Direct check on 900 sampled decision times (horizons 1/5/10 s,
  quantities 300/600/1000, `forecast_quality.csv`): mean absolute error in bps of notional is 0.71 (persistence), 0.74
  (joint ridge) and 0.88 (liquidity ridge), with biases of -0.03, +0.07 and +0.37 bps. So the ridge models are no
  more accurate than persistence here, yet the joint-ridge MPC still gains about $2 per order at rho 0. I have not tested why;
  it may reflect the strategy's depth-aware reallocation more than forecast skill. Do not read the gain as
  evidence of accurate forecasts out of period.
* Typical schedule (N = 1200, rho 0, first to last decision): TWAP 120 each; MPC + joint 156, 146, 128, 131, 121, 122,
  110, 95, 90, 100; depth-adaptive about 125 falling to 98 then 174 at the final instant; oracle 227 first.

## Caveats
One day, different microstructure (wide spreads, thin book, a $580 stock), 331 windows per N and a single regime, so
the confidence intervals are conditional on this day. The oracle is not optimal for rho > 0 (it ignores impact). The
forecasters are impact-unaware at rho > 0. The N grid was not changed, although these orders are large relative to
this book.

## Verification and files
331 windows per rho; inventory conservation exact; proceeds accounting vs fills 3.5e-10 $; terminal liquidation
(0 violations for the baselines and forecast strategies); whole suite 474 passed.
`oos_2012_comparison_all_rho.pdf/png` (one figure, a panel per rho, oracle drawn), `metrics_vs_twap.csv`,
`selected_vs_baselines_paired.csv`, `average_child_schedules.csv`, `forecast_quality.csv`, `checks.json`, trajectories and
child decisions per rho. Reproduce: `python experiments/baselines/run_oos_2012.py --jobs 4`.
