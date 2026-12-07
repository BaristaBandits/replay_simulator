# Paper results: numerical summary

All numbers come from existing experiment outputs; nothing was retrained, re-simulated or re-tuned. Reproduce with `python paper_results/build_paper_results.py && python paper_results/build_report.py`.

## Method and conventions

* Gain over TWAP = TWAP parent implementation shortfall minus the strategy's (bps; positive = better). Dollars = bps x N x arrival mid / 1e4 (equals the proceeds difference when both orders complete). Parent IS values unsold shares at the terminal mid.
* Every mean is taken equally over the 8 order sizes (N = 800..1500) and 331 matched windows (2,648 pairs per strategy, day and rho).
* CIs: paired moving-block bootstrap (block 10, 2000 resamples, seed 0, as in the experiments). The unit resampled is the window; the 8 order sizes of a window are averaged together first, so dependence across sizes is preserved. **These CIs are wider than the pooled-pair CIs in earlier reports, which treated the 8 sizes as independent pairs.** Consequently some earlier 'CI excludes zero' statements no longer hold (e.g. MPC+Joint on 2020-01-30 at rho=0).
* Sources: ITCH rho=0 from `exec_forecast/results_<day>` (+ depth-adaptive from `baselines/results`); ITCH rho>0 from `baselines/results_rho`; LOBSTER from `baselines/results_oos_2012`.

## Data that are unavailable (not estimated)

* **MPC + Liquidity Ridge was only run at rho=0 on ITCH days.** It is absent at rho>0 and on LOBSTER (plotted and tabulated only where it exists).
* **Fallback frequency** was logged only for ITCH rho=0 (`latency_and_fallbacks.csv`). For rho>0 and LOBSTER it is not available. Depth-adaptive TWAP and the oracle have no forecast fallback.
* **Forecast accuracy on the test days** (ITCH 2019-10-30, 2020-01-30) and on LOBSTER was never computed for the forecasting table: the forecaster evaluation used the validation day only. LOBSTER does have a small direct check (900 decision times, `results_oos_2012/forecast_quality.csv`, different sampling, so not mixed into the table).
* Greedy and TWAP-rollout comparison on validation: only available at rho=0 (all three algorithms) and rollout vs MPC at rho>0 (joint ridge only).

## 1. Main figure

`fig_main_linear.{pdf,png}`, `fig_main_symlog.{pdf,png}` (symlog linear threshold 0.03 bps), data in `fig_main_data.csv`. The oracle is the rho=0 perfect-foresight schedule replayed at each rho: optimal only at rho=0, and not an upper bound at rho>0.

## 2. Forecasting table (validation day 2019-07-30 only)

LaTeX: `forecast_table.tex`; full CSV `forecast_table.csv`. Grid: h = 1..10 s, q = 100, 200, ..., 1500 (150 cells); identical 2,970,150 validation examples for every model and block. Liquidity-only depth-cost rows are exact aggregates of the per-(h,q) results restricted to this grid. Direction accuracy is over non-tied examples; persistence has none. **Test split: not available for any model.**

| target | model | split | n | mae_bps | rmse_bps | mae_red_pct | rmse_red_pct | dir_acc_nonties | majority_dir_acc |
|---|---|---|---|---|---|---|---|---|---|
| Joint proceeds | Persistence | validation 2019-07-30 | 2,970,150 | 0.7617 | 1.1109 | 0.00 | 0.00 | n/a | 0.508 |
| Joint proceeds | Snapshot LightGBM | validation 2019-07-30 | 2,970,150 | 0.7625 | 1.1106 | -0.11 | 0.02 | 0.506 | 0.508 |
| Joint proceeds | Temporal Ridge | validation 2019-07-30 | 2,970,150 | 0.7640 | 1.1082 | -0.30 | 0.25 | 0.528 | 0.508 |
| Joint proceeds | Temporal LightGBM | validation 2019-07-30 | 2,970,150 | 0.7628 | 1.1104 | -0.14 | 0.05 | 0.522 | 0.508 |
| Liquidity-only (depth cost) | Persistence | validation 2019-07-30 | 2,970,150 | 0.2157 | 0.2965 | 0.00 | 0.00 | n/a | 0.504 |
| Liquidity-only (depth cost) | Snapshot LightGBM | validation 2019-07-30 | 2,970,150 | 0.1818 | 0.2343 | 15.72 | 20.97 | 0.721 | 0.504 |
| Liquidity-only (depth cost) | Temporal Ridge | validation 2019-07-30 | 2,970,150 | 0.1788 | 0.2326 | 17.12 | 21.56 | 0.725 | 0.504 |
| Liquidity-only (depth cost) | Temporal LightGBM | validation 2019-07-30 | 2,970,150 | 0.1800 | 0.2322 | 16.53 | 21.70 | 0.724 | 0.504 |
| Liquidity-only, reconstructed proceeds | Persistence | validation 2019-07-30 | 2,970,150 | 0.7617 | 1.1109 | 0.00 | 0.00 | n/a | n/a |
| Liquidity-only, reconstructed proceeds | Snapshot LightGBM | validation 2019-07-30 | 2,970,150 | 0.7737 | 1.1072 | -1.56 | 0.47 | n/a | n/a |
| Liquidity-only, reconstructed proceeds | Temporal Ridge | validation 2019-07-30 | 2,970,150 | 0.7709 | 1.1070 | -1.28 | 0.46 | n/a | n/a |
| Liquidity-only, reconstructed proceeds | Temporal LightGBM | validation 2019-07-30 | 2,970,150 | 0.7737 | 1.1078 | -1.58 | 0.41 | n/a | n/a |

Reading: joint-proceeds models barely differ from persistence (RMSE reductions 0.02-0.25%, MAE 0.11-0.30% worse). Liquidity-only depth cost is clearly predictable (RMSE ~21-22% lower), but once reconstructed to proceeds the MAE is 1.3-1.6% worse.

## 3. Numerical summary by day and rho

### ITCH 2019-10-30

Mean gain over TWAP:

| rho | Depth-adaptive bps [95% CI] | Depth-adaptive $ | MPC+Persistence bps [95% CI] | MPC+Persistence $ | MPC+Joint bps [95% CI] | MPC+Joint $ | MPC+Liquidity bps [95% CI] | MPC+Liquidity $ | Oracle (replayed rho=0 schedule) bps [95% CI] | Oracle (replayed rho=0 schedule) $ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | +0.0168 [-0.0030, +0.0444] | +0.48 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0726 [+0.0355, +0.1090] | +1.99 | +0.0258 [-0.0106, +0.0710] | +0.75 | +0.5564 [+0.4335, +0.6619] | +15.29 |
| 0.3 | +0.0188 [-0.0012, +0.0461] | +0.51 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0688 [+0.0338, +0.1014] | +1.87 | unavailable | unavailable | +0.5054 [+0.3813, +0.6112] | +13.84 |
| 0.5 | +0.0222 [+0.0015, +0.0486] | +0.58 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0650 [+0.0290, +0.0961] | +1.74 | unavailable | unavailable | +0.4696 [+0.3441, +0.5732] | +12.81 |
| 0.7 | +0.0303 [+0.0094, +0.0563] | +0.79 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0616 [+0.0244, +0.0927] | +1.62 | unavailable | unavailable | +0.4319 [+0.3056, +0.5351] | +11.75 |
| 1.0 | +0.0262 [+0.0080, +0.0499] | +0.77 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0718 [+0.0307, +0.1063] | +1.90 | unavailable | unavailable | +0.4040 [+0.2804, +0.5012] | +10.98 |

Paired differences:

| rho | Joint - Persistence bps [CI] | $ | Joint - Depth-adaptive bps [CI] |  $  |
|---|---|---|---|---|
| 0.0 | +0.0726 [+0.0355, +0.1090] | +1.99 | +0.0558 [+0.0186, +0.0868] | +1.51 |
| 0.3 | +0.0688 [+0.0338, +0.1014] | +1.87 | +0.0500 [+0.0141, +0.0791] | +1.36 |
| 0.5 | +0.0650 [+0.0290, +0.0961] | +1.74 | +0.0428 [+0.0065, +0.0719] | +1.16 |
| 0.7 | +0.0616 [+0.0244, +0.0927] | +1.62 | +0.0313 [-0.0059, +0.0605] | +0.84 |
| 1.0 | +0.0718 [+0.0307, +0.1063] | +1.90 | +0.0456 [+0.0006, +0.0802] | +1.14 |

Completion (MPC+Liquidity: 100% on ITCH rho=0, see `completion_rates.csv`):

| rho | TWAP % orders fully completed (mean fraction filled) | Depth-adaptive % orders fully completed (mean fraction filled) | MPC+Persistence % orders fully completed (mean fraction filled) | MPC+Joint % orders fully completed (mean fraction filled) | Oracle (replayed rho=0 schedule) % orders fully completed (mean fraction filled) |
|---|---|---|---|---|---|
| 0.0 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.3 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.5 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.7 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 1.0 | 100.00 (1.0000) | 99.96 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |

### ITCH 2020-01-30

Mean gain over TWAP:

| rho | Depth-adaptive bps [95% CI] | Depth-adaptive $ | MPC+Persistence bps [95% CI] | MPC+Persistence $ | MPC+Joint bps [95% CI] | MPC+Joint $ | MPC+Liquidity bps [95% CI] | MPC+Liquidity $ | Oracle (replayed rho=0 schedule) bps [95% CI] | Oracle (replayed rho=0 schedule) $ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | +0.0174 [-0.0087, +0.0367] | +0.73 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0191 [-0.0214, +0.0628] | +0.76 | +0.0037 [-0.0426, +0.0439] | +0.24 | +1.0246 [+0.8407, +1.2732] | +37.46 |
| 0.3 | +0.0158 [-0.0110, +0.0373] | +0.66 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0163 [-0.0236, +0.0607] | +0.64 | unavailable | unavailable | +1.0030 [+0.8164, +1.2521] | +36.64 |
| 0.5 | +0.0172 [-0.0115, +0.0413] | +0.70 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0147 [-0.0272, +0.0589] | +0.55 | unavailable | unavailable | +0.9875 [+0.7995, +1.2377] | +36.04 |
| 0.7 | +0.0209 [-0.0097, +0.0472] | +0.82 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0113 [-0.0316, +0.0557] | +0.41 | unavailable | unavailable | +0.9685 [+0.7780, +1.2193] | +35.31 |
| 1.0 | +0.0227 [-0.0023, +0.0432] | +0.97 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0128 [-0.0324, +0.0606] | +0.47 | unavailable | unavailable | +0.9359 [+0.7439, +1.1884] | +34.05 |

Paired differences:

| rho | Joint - Persistence bps [CI] | $ | Joint - Depth-adaptive bps [CI] |  $  |
|---|---|---|---|---|
| 0.0 | +0.0191 [-0.0214, +0.0628] | +0.76 | +0.0017 [-0.0395, +0.0485] | +0.03 |
| 0.3 | +0.0163 [-0.0236, +0.0607] | +0.64 | +0.0005 [-0.0399, +0.0462] | -0.02 |
| 0.5 | +0.0147 [-0.0272, +0.0589] | +0.55 | -0.0026 [-0.0422, +0.0417] | -0.14 |
| 0.7 | +0.0113 [-0.0316, +0.0557] | +0.41 | -0.0097 [-0.0485, +0.0354] | -0.41 |
| 1.0 | +0.0128 [-0.0324, +0.0606] | +0.47 | -0.0099 [-0.0561, +0.0445] | -0.50 |

Completion (MPC+Liquidity: 100% on ITCH rho=0, see `completion_rates.csv`):

| rho | TWAP % orders fully completed (mean fraction filled) | Depth-adaptive % orders fully completed (mean fraction filled) | MPC+Persistence % orders fully completed (mean fraction filled) | MPC+Joint % orders fully completed (mean fraction filled) | Oracle (replayed rho=0 schedule) % orders fully completed (mean fraction filled) |
|---|---|---|---|---|---|
| 0.0 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.3 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.5 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.7 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 1.0 | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) | 99.96 (1.0000) |

### LOBSTER 2012-06-21

Mean gain over TWAP:

| rho | Depth-adaptive bps [95% CI] | Depth-adaptive $ | MPC+Persistence bps [95% CI] | MPC+Persistence $ | MPC+Joint bps [95% CI] | MPC+Joint $ | MPC+Liquidity bps [95% CI] | MPC+Liquidity $ | Oracle (replayed rho=0 schedule) bps [95% CI] | Oracle (replayed rho=0 schedule) $ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | -0.0002 [-0.0260, +0.0257] | -0.14 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0288 [+0.0024, +0.0594] | +2.12 | unavailable | unavailable | +0.4277 [+0.3521, +0.4610] | +28.21 |
| 0.3 | -0.0063 [-0.0374, +0.0268] | -0.69 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0259 [-0.0019, +0.0562] | +1.89 | unavailable | unavailable | +0.3712 [+0.2960, +0.4064] | +24.47 |
| 0.5 | -0.0181 [-0.0514, +0.0157] | -1.63 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.0060 [-0.0248, +0.0367] | +0.39 | unavailable | unavailable | +0.3293 [+0.2562, +0.3579] | +21.55 |
| 0.7 | -0.0237 [-0.0536, +0.0053] | -2.20 | -0.0046 [-0.0132, +0.0000] | -0.39 | -0.0080 [-0.0454, +0.0300] | -0.43 | unavailable | unavailable | +0.2741 [+0.1933, +0.3035] | +17.78 |
| 1.0 | +0.0504 [+0.0282, +0.0728] | +3.72 | -0.0110 [-0.0179, -0.0052] | -0.83 | +0.0649 [+0.0093, +0.1163] | +4.94 | unavailable | unavailable | +0.3126 [+0.2348, +0.3519] | +20.75 |

Paired differences:

| rho | Joint - Persistence bps [CI] | $ | Joint - Depth-adaptive bps [CI] |  $  |
|---|---|---|---|---|
| 0.0 | +0.0288 [+0.0024, +0.0594] | +2.12 | +0.0290 [+0.0050, +0.0551] | +2.26 |
| 0.3 | +0.0259 [-0.0019, +0.0562] | +1.89 | +0.0321 [+0.0028, +0.0634] | +2.58 |
| 0.5 | +0.0060 [-0.0248, +0.0367] | +0.39 | +0.0241 [-0.0154, +0.0592] | +2.02 |
| 0.7 | -0.0034 [-0.0410, +0.0346] | -0.04 | +0.0157 [-0.0145, +0.0460] | +1.77 |
| 1.0 | +0.0759 [+0.0189, +0.1296] | +5.77 | +0.0145 [-0.0381, +0.0600] | +1.22 |

Completion (MPC+Liquidity: 100% on ITCH rho=0, see `completion_rates.csv`):

| rho | TWAP % orders fully completed (mean fraction filled) | Depth-adaptive % orders fully completed (mean fraction filled) | MPC+Persistence % orders fully completed (mean fraction filled) | MPC+Joint % orders fully completed (mean fraction filled) | Oracle (replayed rho=0 schedule) % orders fully completed (mean fraction filled) |
|---|---|---|---|---|---|
| 0.0 | 100.00 (1.0000) | 99.51 (0.9997) | 100.00 (1.0000) | 100.00 (1.0000) | 100.00 (1.0000) |
| 0.3 | 100.00 (1.0000) | 99.13 (0.9993) | 100.00 (1.0000) | 99.96 (1.0000) | 99.74 (1.0000) |
| 0.5 | 100.00 (1.0000) | 98.72 (0.9989) | 100.00 (1.0000) | 99.74 (0.9998) | 99.58 (0.9999) |
| 0.7 | 99.70 (0.9999) | 97.13 (0.9978) | 99.89 (1.0000) | 97.73 (0.9984) | 98.56 (0.9993) |
| 1.0 | 91.47 (0.9911) | 89.92 (0.9867) | 93.47 (0.9937) | 84.93 (0.9740) | 84.86 (0.9816) |

### Fallback frequency (ITCH, rho=0 only; MPC strategies)

| day | strategy | forecast cells | unavailable (insufficient depth) % | interpolation fallback % | decisions with no feasible schedule % |
|---|---|---|---|---|---|
| 2019-10-30 | mpc+persistence | 10049160 | 0.0998 | 0.0000 | 0.0 |
| 2019-10-30 | mpc+joint_ridge | 14129645 | 0.1198 | 0.0238 | 0.0 |
| 2019-10-30 | mpc+liquidity_ridge | 13245285 | 0.1039 | 0.0201 | 0.0 |
| 2020-01-30 | mpc+persistence | 10049160 | 0.1612 | 0.0000 | 0.0 |
| 2020-01-30 | mpc+joint_ridge | 15270287 | 0.1361 | 0.0537 | 0.0 |
| 2020-01-30 | mpc+liquidity_ridge | 14548361 | 0.1581 | 0.0599 | 0.0 |

LOBSTER and rho>0: unavailable (not logged).

### Oracle capture at rho=0 (ratio of aggregate gains on matched completed orders)

| panel | day | matched_completed_orders | n_orders | sum_mpc_joint_gain_usd | sum_oracle_gain_usd | oracle_capture_pct |
|---|---|---|---|---|---|---|
| ITCH 2019-10-30 | 2019-10-30 | 2648 | 2648 | 5271.81 | 40480.1 | 13.02 |
| ITCH 2020-01-30 | 2020-01-30 | 2648 | 2648 | 2004.79 | 99198.23 | 2.02 |
| LOBSTER 2012-06-21 | 2012-06-21 | 2648 | 2648 | 5617.48 | 74708.85 | 7.52 |

## 4. Gain versus parent order size (mean over windows; bps / $)

All sizes and rho: `gain_by_order_size.csv`. Correlations are across the 8 sizes (descriptive only, no CI).

| panel | rho | strategy | N=800 bps/$ | N=1500 bps/$ | corr(N, bps) | corr(N, $) |
|---|---|---|---|---|---|---|
| ITCH 2019-10-30 | 0.0 | MPC+Joint | +0.0826 / +1.60 | +0.0641 / +2.33 | -0.91 | +0.95 |
| ITCH 2019-10-30 | 0.0 | Depth-adaptive | +0.0186 / +0.36 | +0.0191 / +0.69 | +0.56 | +0.88 |
| ITCH 2019-10-30 | 0.0 | Oracle (replayed rho=0 schedule) | +0.6316 / +12.25 | +0.5008 / +18.21 | -0.98 | +1.00 |
| ITCH 2019-10-30 | 1.0 | MPC+Joint | +0.0947 / +1.84 | +0.0418 / +1.52 | -0.96 | -0.42 |
| ITCH 2019-10-30 | 1.0 | Depth-adaptive | +0.0151 / +0.29 | +0.0294 / +1.07 | +0.87 | +0.95 |
| ITCH 2019-10-30 | 1.0 | Oracle (replayed rho=0 schedule) | +0.4988 / +9.68 | +0.3355 / +12.20 | -0.98 | +0.99 |
| ITCH 2020-01-30 | 0.0 | MPC+Joint | +0.0177 / +0.45 | +0.0318 / +1.53 | +0.79 | +0.90 |
| ITCH 2020-01-30 | 0.0 | Depth-adaptive | +0.0053 / +0.14 | +0.0264 / +1.27 | +0.86 | +0.91 |
| ITCH 2020-01-30 | 0.0 | Oracle (replayed rho=0 schedule) | +1.1135 / +28.59 | +0.9567 / +46.06 | -0.99 | +1.00 |
| ITCH 2020-01-30 | 1.0 | MPC+Joint | +0.0229 / +0.59 | +0.0177 / +0.85 | +0.00 | +0.52 |
| ITCH 2020-01-30 | 1.0 | Depth-adaptive | -0.0033 / -0.08 | +0.0385 / +1.85 | +0.92 | +0.95 |
| ITCH 2020-01-30 | 1.0 | Oracle (replayed rho=0 schedule) | +1.0534 / +27.05 | +0.8387 / +40.38 | -0.99 | +1.00 |
| LOBSTER 2012-06-21 | 0.0 | MPC+Joint | +0.0086 / +0.40 | +0.0479 / +4.20 | +0.99 | +0.99 |
| LOBSTER 2012-06-21 | 0.0 | Depth-adaptive | +0.0160 / +0.75 | -0.0201 / -1.76 | -0.89 | -0.86 |
| LOBSTER 2012-06-21 | 0.0 | Oracle (replayed rho=0 schedule) | +0.5029 / +23.50 | +0.3780 / +33.11 | -0.97 | +1.00 |
| LOBSTER 2012-06-21 | 1.0 | MPC+Joint | +0.0026 / +0.13 | +0.1393 / +12.21 | +0.99 | +0.98 |
| LOBSTER 2012-06-21 | 1.0 | Depth-adaptive | +0.0191 / +0.90 | +0.0950 / +8.32 | +0.98 | +0.97 |
| LOBSTER 2012-06-21 | 1.0 | Oracle (replayed rho=0 schedule) | +0.3584 / +16.75 | +0.2995 / +26.24 | -0.86 | +0.99 |

## 5. Why MPC: validation comparison (2019-07-30, rho=0)

| algorithm | forecaster | gain_bps [CI] | gain_usd |
|---|---|---|---|
| greedy | joint_ridge | -0.1667 [-0.2481, -0.1029] | -4.15 |
| greedy | liquidity_ridge | -0.1803 [-0.2609, -0.1129] | -4.47 |
| greedy | persistence | -0.1183 [-0.1752, -0.0722] | -2.96 |
| mpc | joint_ridge | +0.0422 [-0.0173, +0.0741] | 1.02 |
| mpc | liquidity_ridge | -0.0334 [-0.0903, +0.0120] | -0.76 |
| mpc | persistence | +0.0000 [+0.0000, +0.0000] | 0.0 |
| rollout | joint_ridge | +0.0315 [-0.0292, +0.0661] | 0.76 |
| rollout | liquidity_ridge | -0.0428 [-0.1060, +0.0070] | -0.95 |
| rollout | persistence | +0.0000 [+0.0000, +0.0000] | 0.0 |

At rho>0 only rollout vs MPC (joint ridge) was compared, on validation (mean bps over TWAP); MPC was selected at every rho:

| rho | selected | val_rollout+joint_ridge | val_mpc+joint_ridge |
|---|---|---|---|
| 0.3 | mpc+joint_ridge | 0.0389 | 0.0478 |
| 0.5 | mpc+joint_ridge | 0.0459 | 0.0527 |
| 0.7 | mpc+joint_ridge | 0.0553 | 0.0594 |
| 1.0 | mpc+joint_ridge | 0.0759 | 0.0781 |

Greedy loses to TWAP with every forecaster; rollout and MPC with joint ridge are the only positive variants; MPC is higher than rollout at every rho on validation (differences of 0.002-0.009 bps are small and carry no CI here).

## 6. LOBSTER (2012-06-21) versus ITCH test days (2019-10-30, 2020-01-30)

Statistics at the 331 window start snapshots per day. ITCH reference = pooled over the two ITCH test days (662 snapshots).

| metric | ITCH 10-30 mean | ITCH 2020 mean | ITCH avg of day means | LOBSTER mean | LOBSTER - ITCH | ratio | LOBSTER median | ITCH avg of medians |
|---|---|---|---|---|---|---|---|---|
| mid price ($) | 242.5 | 321 | 281.7 | 583.7 | +302 | 2.07 | 583.5 | 281.6 |
| spread ($) | 0.0245 | 0.0413 | 0.0329 | 0.1501 | +0.1172 | 4.56 | 0.14 | 0.03 |
| spread (ticks of $0.01) | 2.45 | 4.13 | 3.29 | 15.01 | +11.72 | 4.56 | 14 | 3 |
| spread (bps of mid) | 1.011 | 1.287 | 1.149 | 2.571 | +1.423 | 2.24 | 2.403 | 1.036 |
| best-bid size (shares) | 232.4 | 182 | 207.2 | 154.7 | -52.44 | 0.75 | 100 | 150 |
| cumulative bid depth, 5 levels (shares) | 1646 | 995.9 | 1321 | 790.1 | -530.9 | 0.60 | 600 | 991.5 |
| cumulative bid depth, 10 levels (shares) | 3387 | 2291 | 2839 | 1704 | -1135 | 0.60 | 1308 | 2368 |

("ITCH avg of day means" is the equal-weight average of the two day means; both days have 331 snapshots so it equals the pooled mean.)

## 7. Appendix material retained

All-strategy comparisons: `experiments/baselines/results*/metrics_vs_twap*.csv`, `experiments/exec_forecast/results*/`, and the existing plots there.
