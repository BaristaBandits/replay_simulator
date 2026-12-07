"""Assemble the paper results from EXISTING experiment outputs. Nothing is retrained or re-simulated.

    python paper_results/build_paper_results.py
Outputs go to paper_results/ (figures, CSVs, LaTeX table, REPORT.md).
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_results"
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lobster_replay.evaluation import block_bootstrap_mean  # noqa: E402

EXP = ROOT / "experiments"
RHOS = [0.0, 0.3, 0.5, 0.7, 1.0]
DAYS = {"ITCH 2019-10-30": "2019-10-30", "ITCH 2020-01-30": "2020-01-30", "LOBSTER 2012-06-21": "2012-06-21"}
VAL = "2019-07-30"
BLOCK, NBOOT, SEED = 10, 2000, 0          # identical to experiments/*/config.json
CORE = ["twap", "depth_adaptive", "mpc+persistence", "mpc+joint_ridge", "mpc+liquidity_ridge", "oracle"]
NAME = {"twap": "TWAP", "depth_adaptive": "Depth-adaptive TWAP", "mpc+persistence": "MPC + Persistence",
        "mpc+joint_ridge": "MPC + Joint Ridge", "mpc+liquidity_ridge": "MPC + Liquidity Ridge",
        "oracle": "Oracle schedule (optimal only at rho=0)"}
STY = {"twap": dict(color="#222222", marker=None, ls="-", lw=1.6),
       "depth_adaptive": dict(color="#E69F00", marker="s", ls="-", lw=1.4),
       "mpc+persistence": dict(color="#999999", marker="^", ls="--", lw=1.4),
       "mpc+joint_ridge": dict(color="#0072B2", marker="o", ls="-", lw=1.8),
       "mpc+liquidity_ridge": dict(color="#009E73", marker="D", ls="-", lw=1.4),
       "oracle": dict(color="#D55E00", marker="v", ls=":", lw=1.6)}
KEEP = ["strategy", "N", "starting_time", "total_proceeds", "completion_rate", "fully_completed", "is_parent_bps",
        "arrival_mid"]


def load_traj(day, rho):
    """Per-(window, N) trajectories for one day and rho, from the existing result files."""
    if day == "2012-06-21":
        f = EXP / f"baselines/results_oos_2012/trajectories_rho{rho:g}.csv.gz"
        return pd.read_csv(f)[KEEP]
    if rho > 0:
        t = pd.read_csv(EXP / f"baselines/results_rho/trajectories_rho{rho:g}.csv.gz")
        return t[t.day == day][KEEP]
    a = pd.read_csv(EXP / f"exec_forecast/results_{day}/trajectories.csv.gz")[KEEP]
    b = pd.read_csv(EXP / "baselines/results/baseline_trajectories.csv.gz")
    b = b[(b.day == day) & (b.strategy == "depth_adaptive")][KEEP]
    return pd.concat([a, b], ignore_index=True)


def wide(t, col):
    return t.pivot(index=["starting_time", "N"], columns="strategy", values=col).sort_index()


def gains(t):
    """Gain over TWAP (parent IS, positive = better) in bps and $, per (window, N); plus the TWAP-matched frame."""
    isb, arr = wide(t, "is_parent_bps"), wide(t, "arrival_mid")["twap"]
    N = isb.index.get_level_values("N").to_numpy()
    g_bps = isb.rsub(isb["twap"], axis=0)
    g_usd = g_bps.mul(N * arr.to_numpy() / 1e4, axis=0)
    return g_bps, g_usd


def window_series(df):
    """Mean over order sizes within each window (equal weight per N), indexed by window time."""
    return df.groupby(level="starting_time").mean()


def ci(x):
    return block_bootstrap_mean(np.asarray(x, float), BLOCK, NBOOT, SEED)


def stat(x_win):
    lo, hi = ci(x_win)
    return float(np.mean(x_win)), lo, hi


# ------------------------------------------------------------------------------------------- core computations
def compute_all():
    rows, pair_rows, comp_rows, size_rows, cap_rows = [], [], [], [], []
    for label, day in DAYS.items():
        for rho in RHOS:
            t = load_traj(day, rho)
            gb, gu = gains(t)
            wb, wu = window_series(gb), window_series(gu)
            nwin, nN = wb.shape[0], gb.index.get_level_values("N").nunique()
            for s in CORE:
                if s not in gb:
                    rows.append(dict(panel=label, day=day, rho=rho, strategy=s, available=False))
                    continue
                m, lo, hi = stat(wb[s].to_numpy())
                mu, ulo, uhi = stat(wu[s].to_numpy())
                rows.append(dict(panel=label, day=day, rho=rho, strategy=s, available=True, n_windows=nwin, n_sizes=nN,
                                 gain_bps=m, ci_lo_bps=lo, ci_hi_bps=hi, gain_usd=mu, ci_lo_usd=ulo, ci_hi_usd=uhi))
            for a, b, nm in [("mpc+joint_ridge", "mpc+persistence", "joint_minus_persistence"),
                             ("mpc+joint_ridge", "depth_adaptive", "joint_minus_depth_adaptive")]:
                d_b, d_u = (wb[a] - wb[b]).to_numpy(), (wu[a] - wu[b]).to_numpy()
                m, lo, hi = stat(d_b)
                mu, ulo, uhi = stat(d_u)
                pair_rows.append(dict(panel=label, day=day, rho=rho, comparison=nm, diff_bps=m, ci_lo_bps=lo,
                                      ci_hi_bps=hi, diff_usd=mu, ci_lo_usd=ulo, ci_hi_usd=uhi,
                                      ci_excludes_zero=bool(lo > 0 or hi < 0)))
            # completion
            fc, cr = wide(t, "fully_completed"), wide(t, "completion_rate")
            for s in CORE:
                if s in fc:
                    comp_rows.append(dict(panel=label, day=day, rho=rho, strategy=s,
                                          pct_orders_fully_completed=100 * fc[s].astype(float).mean(),
                                          mean_fraction_filled=cr[s].mean(), n_incomplete=int((~fc[s].astype(bool)).sum()),
                                          n_orders=len(fc)))
            # by size (mean over windows)
            for s in ["depth_adaptive", "mpc+joint_ridge", "oracle"]:
                for n_, g in gb[s].groupby(level="N"):
                    size_rows.append(dict(panel=label, day=day, rho=rho, strategy=s, N=n_, gain_bps=g.mean(),
                                          gain_usd=gu[s].xs(n_, level="N").mean()))
            if rho == 0:
                pr = wide(t, "total_proceeds")
                ok = fc[["twap", "oracle", "mpc+joint_ridge"]].astype(bool).all(axis=1)
                num = (pr["mpc+joint_ridge"] - pr["twap"])[ok].sum()
                den = (pr["oracle"] - pr["twap"])[ok].sum()
                cap_rows.append(dict(panel=label, day=day, matched_completed_orders=int(ok.sum()), n_orders=len(ok),
                                     sum_mpc_joint_gain_usd=num, sum_oracle_gain_usd=den, oracle_capture_pct=100 * num / den))
    return (pd.DataFrame(rows), pd.DataFrame(pair_rows), pd.DataFrame(comp_rows), pd.DataFrame(size_rows),
            pd.DataFrame(cap_rows))


# ------------------------------------------------------------------------------------------------- figure
def figure(S, scale):
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=True)
    dodge = {s: (i - 2.5) * 0.012 for i, s in enumerate(CORE)}
    for ax, label in zip(axs, DAYS):
        ax.axhline(0, color=STY["twap"]["color"], lw=STY["twap"]["lw"], zorder=1)
        for s in CORE[1:]:
            d = S[(S.panel == label) & (S.strategy == s) & S.available].sort_values("rho")
            if d.empty:
                continue
            x = d.rho.to_numpy() + dodge[s]
            y = d.gain_bps.to_numpy()
            e = np.vstack([y - d.ci_lo_bps, d.ci_hi_bps - y])
            st = STY[s]
            ax.errorbar(x, y, yerr=e, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=5.5,
                        capsize=2.5, elinewidth=1, zorder=3)
        ax.set_title(label)
        ax.set_xlabel(r"impact persistence $\rho$")
        ax.set_xticks(RHOS)
        ax.grid(True, color="#dddddd", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=0.03, linscale=0.8)
            ax.set_yticks([-0.1, -0.03, 0, 0.03, 0.1, 0.3, 1, 3])
            ax.set_yticklabels(["-0.1", "-0.03", "0", "0.03", "0.1", "0.3", "1", "3"])
    axs[0].set_ylabel("improvement over TWAP (bps of parent IS)")
    handles = [plt.Line2D([], [], color=STY[s]["color"], marker=STY[s]["marker"], ls=STY[s]["ls"], lw=STY[s]["lw"])
               for s in CORE]
    fig.legend(handles, [NAME[s] for s in CORE], loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.995, "Oracle = perfect-foresight schedule computed for rho=0, replayed at each rho: optimal only at rho=0, "
             "not an upper bound at rho>0.  MPC + Liquidity Ridge: only run at rho=0 on ITCH days.  "
             "Mean over 8 order sizes x 331 windows; 95% paired block-bootstrap CI (windows resampled, sizes kept together).",
             ha="center", va="top", fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_main_{scale}.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ forecasting table
def forecasting():
    O = ROOT / "outputs"
    rows = []
    q15 = list(range(100, 1501, 100))
    # (A) joint proceeds target: 15 sizes x h=1..10, 2,970,150 validation examples; all models identical samples.
    J = pd.read_csv(O / "temporal_forecaster/val_metrics_overall.csv").set_index("model")
    jm = [("persistence", "Persistence"), ("snapshot_lgbm", "Snapshot LightGBM"), ("ridge_temporal", "Temporal Ridge"),
          ("lgbm_snap_temporal", "Temporal LightGBM")]
    for k, nm in jm:
        r = J.loc[k]
        rows.append(dict(target="Joint proceeds", model=nm, split="validation 2019-07-30", n=int(r.n), mae_bps=r.mae_bps,
                         rmse_bps=r.rmse_bps, mae_red_pct=r.mae_improvement_pct, rmse_red_pct=r.rmse_improvement_pct,
                         dir_acc_nonties=np.nan if k == "persistence" else r.dir_acc_nonties,
                         majority_dir_acc=r.majority_dir_acc))
    # (B) liquidity-only target (depth cost), restricted to the same 15 sizes -> exact aggregation of by-(h,q) rows
    L = pd.read_csv(O / "liquidity_forecaster/val_liquidity_by_hq.csv")
    L = L[L.q.isin(q15)]
    lm = [("persistence", "Persistence"), ("lgbm_snapshot", "Snapshot LightGBM"), ("ridge_temporal", "Temporal Ridge"),
          ("lgbm_snap_temporal", "Temporal LightGBM")]
    agg = {}
    for k, nm in lm:
        g = L[L.model == k]
        n = g.n.sum()
        mae = (g.n * g.mae_bps).sum() / n
        rmse = np.sqrt((g.n * g.rmse_bps ** 2).sum() / n)
        w = g.n * (1 - g.p_tie)
        da = (w * g.dir_acc_nonties).sum() / w.sum()
        maj = (w * g.majority_dir_acc_nonties).sum() / w.sum()
        agg[k] = (n, mae, rmse, da, maj)
    for k, nm in lm:
        n, mae, rmse, da, maj = agg[k]
        rows.append(dict(target="Liquidity-only (depth cost)", model=nm, split="validation 2019-07-30", n=int(n),
                         mae_bps=mae, rmse_bps=rmse, mae_red_pct=100 * (1 - mae / agg["persistence"][1]),
                         rmse_red_pct=100 * (1 - rmse / agg["persistence"][2]),
                         dir_acc_nonties=np.nan if k == "persistence" else da, majority_dir_acc=maj))
    # (C) liquidity forecasts reconstructed to proceeds (best bid held) - same samples as (A)
    P = pd.read_csv(O / "liquidity_forecaster/val_proc_compare_15q_overall.csv").set_index("model")
    for k, nm, src in [("persistence", "Persistence", "persistence"), ("lgbm_snapshot", "Snapshot LightGBM", "lgbm_snapshot"),
                       ("ridge_temporal", "Temporal Ridge", "ridge_temporal"),
                       ("lgbm_snap_temporal", "Temporal LightGBM", "lgbm_snap_temporal")]:
        r = P.loc[src]
        rows.append(dict(target="Liquidity-only, reconstructed proceeds", model=nm, split="validation 2019-07-30",
                         n=int(r.n), mae_bps=r.mae_bps, rmse_bps=r.rmse_bps, mae_red_pct=r.mae_improvement_pct,
                         rmse_red_pct=r.rmse_improvement_pct, dir_acc_nonties=np.nan, majority_dir_acc=np.nan))
    T = pd.DataFrame(rows)
    # test split: explicitly unavailable
    unav = T[T.model != "x"].copy()
    unav = unav.assign(split="test (2019-10-30, 2020-01-30)", n=np.nan)
    for c in ["mae_bps", "rmse_bps", "mae_red_pct", "rmse_red_pct", "dir_acc_nonties", "majority_dir_acc"]:
        unav[c] = np.nan
    T["available"] = True
    unav["available"] = False
    return pd.concat([T, unav], ignore_index=True)


def f(x, d=3):
    return "n/a" if pd.isna(x) else f"{x:.{d}f}"


def latex(T):
    V = T[T.available]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Forecast accuracy on the validation day (2019-07-30), $h=1\ldots10$\,s and $q\in\{100,200,\ldots,1500\}$ shares; "
             r"identical evaluation samples within each target block. Reductions are relative to persistence. "
             r"Direction accuracy is over non-tied examples (persistence predicts no change). "
             r"Test-day forecast accuracy was never computed (test days were not loaded by the forecaster evaluation) and is not reported.}",
             r"\label{tab:forecast}", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & $n$ & MAE (bps) & RMSE (bps) & MAE red.\ (\%) & RMSE red.\ (\%) & Dir.\ acc. \\", r"\midrule"]
    for i, (tg, g) in enumerate(V.groupby("target", sort=False)):
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{tg}}}}} \\")
        for _, r in g.iterrows():
            red = "--" if r.model == "Persistence" else None
            lines.append(" & ".join([r.model, f"{int(r.n):,}".replace(",", r"\,"), f(r.mae_bps, 4), f(r.rmse_bps, 4),
                                     red or f(r.mae_red_pct, 2), red or f(r.rmse_red_pct, 2),
                                     "--" if pd.isna(r.dir_acc_nonties) else f(r.dir_acc_nonties, 3)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "forecast_table.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------ LOBSTER vs ITCH
def market_stats():
    from lobster_replay import targets as TG
    from lobster_replay.data import load_lobster
    from lobster_replay.runner import validate_starts
    from lobster_replay.simulation import starting_times
    out = []
    for label, day in DAYS.items():
        if day == "2012-06-21":
            p = str(ROOT / "data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_{}_10.csv")
            d = load_lobster(p.format("message"), p.format("orderbook"))
        else:
            d = TG.load_day(day)
        ob, times = d.orderbook.to_numpy(np.int64), d.times
        valid, _ = validate_starts(times, starting_times(36000.0, 55800.0, 60.0), [10])
        idx = np.searchsorted(times, np.asarray(valid), side="right") - 1
        o = ob[idx]
        ask_p, ask_s, bid_p, bid_s = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
        bp, bs = o[:, 2::4], o[:, 3::4]
        mid = (ask_p + bid_p) / 2e4
        spread = (ask_p - bid_p) / 1e4
        cum10 = np.where(bp > 0, bs, 0).sum(1)
        cum5 = np.where(bp[:, :5] > 0, bs[:, :5], 0).sum(1)
        for nm, v in [("mid price ($)", mid), ("spread ($)", spread), ("spread (ticks of $0.01)", spread / 0.01),
                      ("spread (bps of mid)", spread / mid * 1e4), ("best-bid size (shares)", bid_s.astype(float)),
                      ("cumulative bid depth, 5 levels (shares)", cum5.astype(float)),
                      ("cumulative bid depth, 10 levels (shares)", cum10.astype(float))]:
            out.append(dict(panel=label, day=day, n_windows=len(v), metric=nm, mean=float(np.mean(v)), median=float(np.median(v))))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------- selection evidence
def selection():
    t = pd.read_csv(EXP / f"exec_forecast/results/trajectories.csv.gz")
    gb, gu = gains(t[KEEP[:0] + list(KEEP)] if False else t[KEEP])
    wb, wu = window_series(gb), window_series(gu)
    rows = []
    for s in [c for c in gb.columns if c not in ("twap", "oracle")]:
        m, lo, hi = stat(wb[s].to_numpy())
        mu = float(wu[s].mean())
        a, fc = s.split("+")
        rows.append(dict(algorithm=a, forecaster=fc, gain_bps=m, ci_lo_bps=lo, ci_hi_bps=hi, gain_usd=mu))
    S0 = pd.DataFrame(rows)
    rr = []
    for r in RHOS[1:]:
        c = json.loads((EXP / f"baselines/results_rho/checks_rho{r:g}.json").read_text())
        rr.append(dict(rho=r, selected=c["selected"], **{f"val_{k}": v for k, v in c["validation_scores_bps"].items()}))
    return S0, pd.DataFrame(rr)


def main():
    OUT.mkdir(exist_ok=True)
    S, P, C, Z, CAP = compute_all()
    S.to_csv(OUT / "fig_main_data.csv", index=False)
    S.to_csv(OUT / "summary_gain_by_day_rho.csv", index=False)
    P.to_csv(OUT / "paired_differences.csv", index=False)
    C.to_csv(OUT / "completion_rates.csv", index=False)
    Z.to_csv(OUT / "gain_by_order_size.csv", index=False)
    CAP.to_csv(OUT / "oracle_capture_rho0.csv", index=False)
    for sc in ("linear", "symlog"):
        figure(S, sc)
    T = forecasting()
    T.to_csv(OUT / "forecast_table.csv", index=False)
    latex(T)
    M = market_stats()
    M.to_csv(OUT / "lobster_vs_itch_market.csv", index=False)
    S0, SR = selection()
    S0.to_csv(OUT / "validation_greedy_rollout_mpc_rho0.csv", index=False)
    SR.to_csv(OUT / "validation_selection_by_rho.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
