"""Write paper_results/REPORT.md from the CSVs produced by build_paper_results.py (exact values, no re-estimation)."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
EXP = R.parent / "experiments"
S, P, C = (pd.read_csv(R / f) for f in ("summary_gain_by_day_rho.csv", "paired_differences.csv", "completion_rates.csv"))
Z, CAP, M = (pd.read_csv(R / f) for f in ("gain_by_order_size.csv", "oracle_capture_rho0.csv", "lobster_vs_itch_market.csv"))
FT, V0, VR = (pd.read_csv(R / f) for f in ("forecast_table.csv", "validation_greedy_rollout_mpc_rho0.csv", "validation_selection_by_rho.csv"))
NAME = {"twap": "TWAP", "depth_adaptive": "Depth-adaptive", "mpc+persistence": "MPC+Persistence", "mpc+joint_ridge": "MPC+Joint",
        "mpc+liquidity_ridge": "MPC+Liquidity", "oracle": "Oracle (replayed rho=0 schedule)"}
def md(df):
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)) + "\n"
def ci(m, lo, hi, d=4): return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"
o = ["# Paper results: numerical summary\n",
"All numbers come from existing experiment outputs; nothing was retrained, re-simulated or re-tuned. Reproduce with "
"`python paper_results/build_paper_results.py && python paper_results/build_report.py`.\n",
"## Method and conventions\n",
"* Gain over TWAP = TWAP parent implementation shortfall minus the strategy's (bps; positive = better). Dollars = bps x N x arrival mid / 1e4 (equals the proceeds difference when both orders complete). Parent IS values unsold shares at the terminal mid.",
"* Every mean is taken equally over the 8 order sizes (N = 800..1500) and 331 matched windows (2,648 pairs per strategy, day and rho).",
"* CIs: paired moving-block bootstrap (block 10, 2000 resamples, seed 0, as in the experiments). The unit resampled is the window; the 8 order sizes of a window are averaged together first, so dependence across sizes is preserved. **These CIs are wider than the pooled-pair CIs in earlier reports, which treated the 8 sizes as independent pairs.** Consequently some earlier 'CI excludes zero' statements no longer hold (e.g. MPC+Joint on 2020-01-30 at rho=0).",
"* Sources: ITCH rho=0 from `exec_forecast/results_<day>` (+ depth-adaptive from `baselines/results`); ITCH rho>0 from `baselines/results_rho`; LOBSTER from `baselines/results_oos_2012`.\n",
"## Data that are unavailable (not estimated)\n",
"* **MPC + Liquidity Ridge was only run at rho=0 on ITCH days.** It is absent at rho>0 and on LOBSTER (plotted and tabulated only where it exists).",
"* **Fallback frequency** was logged only for ITCH rho=0 (`latency_and_fallbacks.csv`). For rho>0 and LOBSTER it is not available. Depth-adaptive TWAP and the oracle have no forecast fallback.",
"* **Forecast accuracy on the test days** (ITCH 2019-10-30, 2020-01-30) and on LOBSTER was never computed for the forecasting table: the forecaster evaluation used the validation day only. LOBSTER does have a small direct check (900 decision times, `results_oos_2012/forecast_quality.csv`, different sampling, so not mixed into the table).",
"* Greedy and TWAP-rollout comparison on validation: only available at rho=0 (all three algorithms) and rollout vs MPC at rho>0 (joint ridge only).\n",
"## 1. Main figure\n",
"`fig_main_linear.{pdf,png}`, `fig_main_symlog.{pdf,png}` (symlog linear threshold 0.03 bps), data in `fig_main_data.csv`. The oracle is the rho=0 perfect-foresight schedule replayed at each rho: optimal only at rho=0, and not an upper bound at rho>0.\n",
"## 2. Forecasting table (validation day 2019-07-30 only)\n",
"LaTeX: `forecast_table.tex`; full CSV `forecast_table.csv`. Grid: h = 1..10 s, q = 100, 200, ..., 1500 (150 cells); identical 2,970,150 validation examples for every model and block. Liquidity-only depth-cost rows are exact aggregates of the per-(h,q) results restricted to this grid. Direction accuracy is over non-tied examples; persistence has none. **Test split: not available for any model.**\n"]
t = FT[FT.available].copy()
t = t.assign(n=t.n.astype(int).map("{:,}".format))
for c, d in [("mae_bps", 4), ("rmse_bps", 4), ("mae_red_pct", 2), ("rmse_red_pct", 2), ("dir_acc_nonties", 3), ("majority_dir_acc", 3)]:
    t[c] = t[c].map(lambda x: "n/a" if pd.isna(x) else f"{x:.{d}f}")
o.append(md(t[["target", "model", "split", "n", "mae_bps", "rmse_bps", "mae_red_pct", "rmse_red_pct", "dir_acc_nonties", "majority_dir_acc"]]))
o.append("Reading: joint-proceeds models barely differ from persistence (RMSE reductions 0.02-0.25%, MAE 0.11-0.30% worse). Liquidity-only depth cost is clearly predictable (RMSE ~21-22% lower), but once reconstructed to proceeds the MAE is 1.3-1.6% worse.\n")
o.append("## 3. Numerical summary by day and rho\n")
for panel in S.panel.unique():
    o.append(f"### {panel}\n")
    rows = []
    for rho in sorted(S.rho.unique()):
        d = S[(S.panel == panel) & (S.rho == rho)].set_index("strategy")
        r = {"rho": rho}
        for s in ["depth_adaptive", "mpc+persistence", "mpc+joint_ridge", "mpc+liquidity_ridge", "oracle"]:
            x = d.loc[s]
            r[NAME[s] + " bps [95% CI]"] = "unavailable" if not x.available else ci(x.gain_bps, x.ci_lo_bps, x.ci_hi_bps)
            r[NAME[s] + " $"] = "unavailable" if not x.available else f"{x.gain_usd:+.2f}"
        rows.append(r)
    o.append("Mean gain over TWAP:\n\n" + md(pd.DataFrame(rows)))
    p = P[P.panel == panel]
    rows = []
    for rho in sorted(p.rho.unique()):
        a = p[(p.rho == rho) & (p.comparison == "joint_minus_persistence")].iloc[0]
        b = p[(p.rho == rho) & (p.comparison == "joint_minus_depth_adaptive")].iloc[0]
        rows.append({"rho": rho, "Joint - Persistence bps [CI]": ci(a.diff_bps, a.ci_lo_bps, a.ci_hi_bps), "$": f"{a.diff_usd:+.2f}",
                     "Joint - Depth-adaptive bps [CI]": ci(b.diff_bps, b.ci_lo_bps, b.ci_hi_bps), " $ ": f"{b.diff_usd:+.2f}"})
    o.append("Paired differences:\n\n" + md(pd.DataFrame(rows)))
    c = C[C.panel == panel]
    rows = []
    for rho in sorted(c.rho.unique()):
        r = {"rho": rho}
        for s in ["twap", "depth_adaptive", "mpc+persistence", "mpc+joint_ridge", "oracle"]:
            x = c[(c.rho == rho) & (c.strategy == s)].iloc[0]
            r[NAME[s] + " % orders fully completed (mean fraction filled)"] = f"{x.pct_orders_fully_completed:.2f} ({x.mean_fraction_filled:.4f})"
        rows.append(r)
    o.append("Completion (MPC+Liquidity: 100% on ITCH rho=0, see `completion_rates.csv`):\n\n" + md(pd.DataFrame(rows)))
o.append("### Fallback frequency (ITCH, rho=0 only; MPC strategies)\n")
rows = []
for day in ["2019-10-30", "2020-01-30"]:
    f = pd.read_csv(EXP / f"exec_forecast/results_{day}/latency_and_fallbacks.csv").set_index("strategy")
    for s in ["mpc+persistence", "mpc+joint_ridge", "mpc+liquidity_ridge"]:
        x = f.loc[s]
        rows.append({"day": day, "strategy": s, "forecast cells": int(x.forecast_cells), "unavailable (insufficient depth) %": f"{x.pct_cells_unavailable_insufficient_depth:.4f}",
                     "interpolation fallback %": f"{x.pct_cells_interpolation_fallback:.4f}", "decisions with no feasible schedule %": x.pct_decisions_no_feasible_fallback})
o.append(md(pd.DataFrame(rows)) + "\nLOBSTER and rho>0: unavailable (not logged).\n")
o.append("### Oracle capture at rho=0 (ratio of aggregate gains on matched completed orders)\n")
c2 = CAP.copy(); c2["oracle_capture_pct"] = c2.oracle_capture_pct.map("{:.2f}".format)
o.append(md(c2.round(2)))
o.append("## 4. Gain versus parent order size (mean over windows; bps / $)\n")
rows = []
for panel in Z.panel.unique():
    for rho in (0.0, 1.0):
        for s in ["mpc+joint_ridge", "depth_adaptive", "oracle"]:
            z = Z[(Z.panel == panel) & (Z.rho == rho) & (Z.strategy == s)].sort_values("N")
            rows.append({"panel": panel, "rho": rho, "strategy": NAME[s], "N=800 bps/$": f"{z.gain_bps.iloc[0]:+.4f} / {z.gain_usd.iloc[0]:+.2f}",
                         "N=1500 bps/$": f"{z.gain_bps.iloc[-1]:+.4f} / {z.gain_usd.iloc[-1]:+.2f}",
                         "corr(N, bps)": f"{np.corrcoef(z.N, z.gain_bps)[0,1]:+.2f}", "corr(N, $)": f"{np.corrcoef(z.N, z.gain_usd)[0,1]:+.2f}"})
o.append("All sizes and rho: `gain_by_order_size.csv`. Correlations are across the 8 sizes (descriptive only, no CI).\n\n" + md(pd.DataFrame(rows)))
o.append("## 5. Why MPC: validation comparison (2019-07-30, rho=0)\n")
v = V0.copy()
v["gain_bps [CI]"] = [ci(a, b, c) for a, b, c in zip(v.gain_bps, v.ci_lo_bps, v.ci_hi_bps)]
v["gain_usd"] = v.gain_usd.round(2)
o.append(md(v[["algorithm", "forecaster", "gain_bps [CI]", "gain_usd"]]))
o.append("At rho>0 only rollout vs MPC (joint ridge) was compared, on validation (mean bps over TWAP); MPC was selected at every rho:\n\n" + md(VR.round(4)))
o.append("Greedy loses to TWAP with every forecaster; rollout and MPC with joint ridge are the only positive variants; MPC is higher than rollout at every rho on validation (differences of 0.002-0.009 bps are small and carry no CI here).\n")
o.append("## 6. LOBSTER (2012-06-21) versus ITCH test days (2019-10-30, 2020-01-30)\n")
o.append("Statistics at the 331 window start snapshots per day. ITCH reference = pooled over the two ITCH test days (662 snapshots).\n")
rows = []
for m in M.metric.unique():
    d = M[M.metric == m]
    it = d[d.panel.str.startswith("ITCH")]
    l = d[d.panel.str.startswith("LOBSTER")].iloc[0]
    im, imed = it["mean"].mean(), it["median"].mean()
    rows.append({"metric": m, "ITCH 10-30 mean": f"{it['mean'].iloc[0]:.4g}", "ITCH 2020 mean": f"{it['mean'].iloc[1]:.4g}", "ITCH avg of day means": f"{im:.4g}",
                 "LOBSTER mean": f"{l['mean']:.4g}", "LOBSTER - ITCH": f"{l['mean']-im:+.4g}", "ratio": f"{l['mean']/im:.2f}",
                 "LOBSTER median": f"{l['median']:.4g}", "ITCH avg of medians": f"{imed:.4g}"})
o.append(md(pd.DataFrame(rows)))
o.append("(\"ITCH avg of day means\" is the equal-weight average of the two day means; both days have 331 snapshots so it equals the pooled mean.)\n")
o.append("## 7. Appendix material retained\n\nAll-strategy comparisons: `experiments/baselines/results*/metrics_vs_twap*.csv`, `experiments/exec_forecast/results*/`, and the existing plots there.\n")
(R / "REPORT.md").write_text("\n".join(o))
