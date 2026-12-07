# Classical execution baselines vs TWAP and the selected joint-forecast strategy

Validation 2019-07-30, tests 2019-10-30 and 2020-01-30. N = 800..1500 (step 100), T = 10 s, dt = 1 s, rho = 0, the same
331 windows and starting books as before (2,648 paired window-N pairs per strategy per day). Baseline parameters are
fixed (alpha = 0.25, kappa = 0.5 per second) and were not tuned on any day. Nothing was retrained; the simulator,
TWAP, forecasters and earlier results are untouched (forecast-driven results are reused; the saved TWAP is re-simulated
and matches to $0.00).

**Labels.** The exponential and U-shaped strategies are *literature-inspired scheduling baselines* (shape borrowed from
the queue-reactive-model view and from Obizhaeva-Wang); they are not reproductions of those papers' execution
environments. kappa here is a schedule parameter, not the simulator's rho.

## Selection (validation day only, then frozen)
Mean paired extra bps over TWAP: **MPC + joint ridge +0.0422** vs TWAP rollout + joint ridge +0.0315, so MPC + joint
ridge is the selected strategy for all comparisons.

## Findings (extra proceeds vs TWAP, all N pooled; 95% block-bootstrap CI in the CSVs)

| strategy | 2019-07-30 $ (bps) | 2019-10-30 $ (bps) | 2020-01-30 $ (bps) | beats TWAP in % of windows (val / test1 / test2) |
|---|---|---|---|---|
| Immediate execution | -17.02 (-0.69) | -29.90 (-1.04) | -39.52 (-1.04) | 18 / 13 / 21 |
| Exp. front-loaded | -1.26 (-0.051) | -1.49 (-0.051) | -2.84 (-0.076) | 40 / 39 / 41 |
| Exp. back-loaded | -0.55 (-0.021) | -2.65 (-0.092) | -2.28 (-0.060) | 48 / 37 / 44 |
| U-shaped | -0.65 (-0.026) | -1.02 (-0.036) | -1.22 (-0.033) | 35 / 33 / 40 |
| Depth-adaptive TWAP | +0.09 (+0.003) | +0.48 (+0.017) | +0.73 (+0.017) | 49 / 53 / 53 |
| **MPC + joint ridge (selected)** | +1.02 (+0.042) | +1.99 (+0.073) | +0.76 (+0.019) | 49 / 57 / 48 |
| Controls: TWAP rollout / MPC + persistence | 0 | 0 | 0 | identical to TWAP |
| Oracle (non-causal, reference only) | +13.44 (+0.567) | +15.29 (+0.556) | +37.46 (+1.025) | 96 / 96 / 99 |

Paired improvement of the selected strategy over each baseline (bps, all N, 95% CI):

| baseline | validation | test 2019-10-30 | test 2020-01-30 |
|---|---|---|---|
| Immediate | +0.73 [0.69, 0.77] | +1.11 [1.07, 1.16] | +1.06 [0.99, 1.14] |
| Exp. front | +0.093 [0.075, 0.109] | +0.124 [0.108, 0.140] | +0.095 [0.067, 0.129] |
| Exp. back | +0.063 [0.034, 0.089] | +0.165 [0.141, 0.189] | +0.079 [0.051, 0.104] |
| U-shaped | +0.068 [0.047, 0.087] | +0.109 [0.096, 0.123] | +0.053 [0.037, 0.068] |
| Depth-adaptive | +0.040 [0.025, 0.052] | +0.056 [0.042, 0.069] | **+0.002 [-0.017, 0.022]** |

Reading:
* Immediate execution is clearly worst: it walks the book, losing $17-40 per order, with losses growing with N.
* Every fixed shape that departs from equal slices (front-loaded, back-loaded, U-shaped) is *worse* than TWAP on all
  three days. The queue-reactive intuition (large first, small middle, large last) does not beat TWAP in this replay
  environment at rho = 0.
* The only no-forecast baseline that matches TWAP or better is depth-adaptive TWAP (+0.003 to +0.017 bps). It uses the
  current best-bid size, no prediction. The selected forecast strategy beats it on the validation day and on
  2019-10-30 but is **statistically tied with it on 2020-01-30** (+0.002 bps, CI includes 0).
* All gaps among practical strategies are a few hundredths of a bp (about $1-4 on a ~$250k order); only immediate
  execution is economically large.
* Median improvements (see the CSV) are near zero for the practical strategies, so the means are driven by a minority
  of windows with real depth changes.

## Conventions
* Integer quantities by the largest-remainder rule (ties to the earlier instant), schedules sum to N exactly.
* The final decision requests all remaining inventory for the new baselines; partial fills are never carried by the
  schedule itself. Immediate execution (existing implementation) requests all remaining at every decision. TWAP is the
  existing implementation, unchanged.
* Depth-adaptive: evaluated in real numbers with w = x / K_remaining and D = best-bid size, rounded to nearest (half up),
  capped by x; tiny inventories can round to 0 and are cleared at the final instant.
* Improvements use parent implementation shortfall (unsold shares valued at the terminal mid); dollars =
  extra_bps x N x arrival_mid / 1e4, which equals the raw proceeds difference whenever both orders complete (verified,
  max error 1e-13). **At rho = 0 all orders completed for all strategies on all days (completion 100%)**, so no
  incomplete-order adjustment mattered there.

## Verification
Inventory conservation exact (0), proceeds accounting vs child fills 1.7e-10 $, terminal liquidation (0 violations),
identical windows for every strategy, baselines never read the book beyond the observation. 75 new tests in
`test_baselines.py` (schedule sums and closed forms, depth-adaptive cases, partial fills, determinism, causality);
whole suite 474 passed.

## Files
`baseline_strategies.py`, `test_baselines.py`, `run_baselines.py`, `config.json`; `results/baselines_comparison.pdf` and
`.png` (the single three-panel figure; the oracle is deliberately not drawn), `metrics_vs_twap.csv` (every strategy,
day and N incl. the oracle, controls and TWAP rollout + joint ridge: mean/median $ and bps, CIs, completion, % beating
TWAP), `selected_vs_baselines_paired.csv`, `average_child_schedules.csv`, trajectory and child-decision data, `run_meta.json`.
Reproduce: `python experiments/baselines/run_baselines.py --jobs 4`.

---

# Addendum: positive impact persistence, rho = 0.3, 0.5, 0.7, 1.0

Same windows, N grid, T, dt and fixed baseline parameters; everything re-simulated at each rho (`run_rho_sweep.py`,
outputs in `results_rho/`: per-rho metrics, paired tables, child schedules, checks, one comparison figure per rho
`baselines_comparison_rho{0p3,0p5,0p7,1p0}.pdf/png`, and `rho_sensitivity.pdf/png`). The better of TWAP rollout /
MPC + joint ridge was re-selected per rho on the validation day only; it was MPC + joint ridge every time.

**Caveats.** (1) The learned forecasters predict the *historical* book, so the joint-ridge strategies are impact-unaware
at rho > 0 (they use the true simulated book only for current proceeds). (2) The oracle is the rho = 0 perfect-foresight
schedule executed at rho: it ignores impact, so it is neither optimal nor a guaranteed upper bound for rho > 0 (it is
labelled that way). (3) MPC / rollout + persistence still equal TWAP in every window at all rho.

Extra $ over TWAP per order, pooled over N (val 2019-07-30 / test 2019-10-30 / test 2020-01-30):

| strategy | rho 0 | rho 0.3 | rho 0.5 | rho 0.7 | rho 1 |
|---|---|---|---|---|---|
| Immediate | -17.0/-29.9/-39.5 | -16.7/-29.2/-39.0 | -16.4/-28.4/-38.4 | -15.8/-27.0/-37.6 | -13.6/-21.4/-35.1 |
| Exp. front | -1.3/-1.5/-2.8 | -1.3/-1.5/-2.8 | -1.3/-1.5/-2.8 | -1.3/-1.3/-2.8 | -1.5/-1.2/-3.0 |
| Exp. back | -0.5/-2.6/-2.3 | -0.7/-3.2/-2.6 | -0.9/-3.7/-2.8 | -1.2/-4.3/-3.0 | -1.2/-4.5/-3.3 |
| U-shaped | -0.6/-1.0/-1.2 | -0.6/-1.0/-1.1 | -0.5/-0.9/-1.0 | -0.5/-0.7/-0.9 | -0.2/+0.2/-0.4 |
| Depth-adaptive | +0.1/+0.5/+0.7 | +0.3/+0.5/+0.7 | +0.5/+0.6/+0.7 | +0.8/+0.8/+0.8 | +0.4/+0.8/+1.0 |
| **MPC + joint ridge** | +1.0/+2.0/+0.8 | +1.2/+1.9/+0.6 | +1.3/+1.7/+0.6 | +1.4/+1.6/+0.4 | +1.9/+1.9/+0.5 |
| Oracle schedule | 13.4/15.3/37.5 | 12.8/13.8/36.6 | 12.3/12.8/36.0 | 11.9/11.8/35.3 | 11.6/11.0/34.1 |

Reading (the full numbers with CIs are in the CSVs):
* The picture is **qualitatively unchanged** across rho. Immediate execution stays far the worst (its loss shrinks
  modestly, about 20-30%, as rho grows because TWAP then also pays for its own accumulated impact); front-, back-loaded
  and U-shaped schedules stay at or below TWAP (U-shaped approaches TWAP and is marginally above it only at rho = 1 on
  2019-10-30, +0.2 $).
* MPC + joint ridge stays positive vs TWAP on all days and rho, and beats every classical baseline on the validation day
  and on 2019-10-30 at every rho (paired CIs exclude zero).
* **On 2020-01-30 the selected strategy does not beat depth-adaptive TWAP at any rho** (paired difference
  +0.000 to -0.010 bps, CIs include 0), and its edge over TWAP there shrinks to a CI that includes 0 at rho = 0.5-1.
  Depth-adaptive TWAP, which needs no forecast and reacts to the impacted book, is the more robust practical choice
  across days.
* Because forecasts ignore impact, a policy that models its own impact is the natural next step; this experiment does
  not test that.
* Completion: all orders complete at rho <= 0.7. At rho = 1, only 8 of the 7,944 trajectories per strategy are incomplete:
  exp. back-loaded 6, depth-adaptive 1, oracle 1 (no other strategy) (parent IS accounts for them; see `checks_rho1.json`).
