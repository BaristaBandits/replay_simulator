"""Phase 1: data inspection, execution curves, forecasting targets, EDA, persistence baseline.

    python run_phase1.py                 # inspect all days, build curves, analyse DEV days
    python run_phase1.py --split holdout # ONLY at final evaluation time

Inspection and curve construction (data quality, no outcomes) run on all five days. The
exploratory analysis and the persistence baseline run on the chosen split only; by default
the three development days. Outputs: outputs/phase1/ (tables, plots, REPORT.md);
processed curves: data/processed/aapl_curves/*.parquet (both git-ignored).
"""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay import targets as T  # noqa: E402

# palette: default categorical slots 1-5 (fixed per day), aggregate in text ink
DAY_COLOR = dict(zip(T.DAYS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
POOLED, INK, INK2, GRID = "#191919", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#519ced", "#efefef", "#f08a8b", "#b3262a"])
H_COLORS = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]   # ordinal horizons, light -> dark

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
})

LAGS = np.arange(1, 61)
SHOW_Q = (100, 500, 1000, 1500)
SHOW_H = (1, 2, 5, 10)


# =============================================================================== 1. inspection
def inspect_day(date, d):
    m, ob = d.messages, d.orderbook.to_numpy(np.int64)
    t = d.times
    with gzip.open(T.day_paths(date)[0], "rt") as f:
        first = f.readline().split(",")[0]
    decimals = len(first.split(".")[1]) if "." in first else 0
    bp, bs = T.bid_arrays(ob)
    ap, as_ = ob[:, 0::4], ob[:, 1::4]
    a_occ = (as_ > 0) & (ap < T.DUMMY_ASK)
    bid, ask = bp[:, 0], np.where(a_occ[:, 0], ap[:, 0], 0)
    two = (bid > 0) & (ask > 0)
    win = (t >= T.ANALYSIS_WINDOW[0]) & (t <= T.ANALYSIS_WINDOW[1])
    gaps = np.diff(t)
    bad_order = ((np.diff(np.where(bs > 0, bp, np.nan), axis=1) >= 0).any(axis=1)
                 | (np.diff(np.where(a_occ, ap, np.nan), axis=1) <= 0).any(axis=1))
    lv_diff = -np.diff(np.where(bs > 0, bp, np.nan), axis=1)
    sec = np.floor(t).astype(int)
    session_secs = np.arange(T.SESSION[0], T.SESSION[1])
    empty_secs = np.setdiff1d(session_secs, sec).size
    vc = m["event_type"].value_counts().sort_index()
    return {
        "date": date, "rows": len(m), "first_time": float(t[0]), "last_time": float(t[-1]),
        "time_decimals": decimals,
        "median_gap_ms": float(np.median(gaps) * 1e3), "mean_events_per_s": len(m) / (t[-1] - t[0]),
        "max_gap_s": float(gaps.max()), "max_gap_at": float(t[np.argmax(gaps)]),
        "dup_timestamp_frac": float(np.mean(gaps == 0)),
        "session_seconds_without_event": int(empty_secs),
        **{f"type_{k}": int(v) for k, v in vc.items()},
        "halts": int(vc.get(7, 0)),
        "crossed_or_locked_rows": int((two & (bid >= ask)).sum()),
        "crossed_or_locked_rows_10to1530": int((two & (bid >= ask) & win).sum()),
        "empty_bid_rows": int((bid == 0).sum()), "empty_ask_rows": int((ask == 0).sum()),
        "rows_lt10_bid_levels": int(((bs > 0).sum(1) < 10).sum()),
        "rows_lt10_ask_levels": int((a_occ.sum(1) < 10).sum()),
        "price_order_violations": int(bad_order.sum()),
        "min_level_gap_$": float(np.nanmin(lv_diff) / 1e4),
        "median_level_gap_$": float(np.nanmedian(lv_diff) / 1e4),
        "bid_min_$": float(bid[bid > 0].min() / 1e4), "bid_max_$": float(bid.max() / 1e4),
        "nan_values": int(d.orderbook.isna().sum().sum() + m.isna().sum().sum()),
    }


# =============================================================================== helpers
def window(c):
    return (c["t"] >= T.ANALYSIS_WINDOW[0]) & (c["t"] <= T.ANALYSIS_WINDOW[1])


def acf(x, lags=LAGS):
    x = np.asarray(x, float)
    out = []
    for k in lags:
        a, b = x[:-k], x[k:]
        ok = np.isfinite(a) & np.isfinite(b)
        out.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan)
    return np.array(out)


def mae_rmse(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    return (np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), e.size) if e.size else (np.nan, np.nan, 0)


def legend_days(ax, days, pooled=True, **kw):
    hs = [plt.Line2D([], [], color=DAY_COLOR[d], lw=2, label=d) for d in days]
    if pooled:
        hs.append(plt.Line2D([], [], color=POOLED, lw=2, ls="--", label="pooled"))
    ax.legend(handles=hs, **kw)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name)
    plt.close(fig)
    return name


# =============================================================================== 4-5. analysis
def analyse(curves, days, out):
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    W = {d: curves[d][window(curves[d])].reset_index(drop=True) for d in days}
    TG = {d: {h: make_tg(curves[d], h)[window(curves[d]).to_numpy()].reset_index(drop=True)
              for h in T.HORIZONS} for d in days}
    pooled = pd.concat([W[d].assign(date=d) for d in days], ignore_index=True)
    qs = T.QUANTITIES
    tables = {}

    # ---- A. liquidity --------------------------------------------------------------------
    rows = []
    for d, c in list(W.items()) + [("pooled", pooled)]:
        for L in T.DEPTH_LEVELS:
            for kind in ("depth", "notional"):
                x = c[f"{kind}_{L}"]
                rows.append({"date": d, "measure": f"{kind}_{L}", "mean": x.mean(), "p10": x.quantile(.1),
                             "p50": x.median(), "p90": x.quantile(.9)})
    tables["A_liquidity_summary"] = pd.DataFrame(rows)

    for kind, unit, fname in (("depth", "shares", "A1_depth_distributions.png"),
                              ("notional", "$", "A2_notional_distributions.png")):
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
        for ax, L in zip(axs, T.DEPTH_LEVELS):
            allx = pooled[f"{kind}_{L}"]
            bins = np.geomspace(max(allx.quantile(.001), 1), allx.quantile(.999), 60)
            for d in days:
                ax.hist(W[d][f"{kind}_{L}"], bins=bins, density=True, histtype="step", color=DAY_COLOR[d], lw=1.6)
            ax.hist(allx, bins=bins, density=True, histtype="step", color=POOLED, ls="--", lw=1.4)
            ax.set_xscale("log")
            ax.set_title(f"Cumulative bid {kind}, levels 1–{L}" if L > 1 else f"Bid {kind}, level 1")
            ax.set_xlabel(unit)
            ax.set_yticks([])
        legend_days(axs[0], days, loc="upper left", fontsize=7)
        save(fig, plots, fname)

    # intraday (full session, 5-minute buckets of the median)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for d in days:
        c = curves[d]
        b = (c["t"] // 300) * 300
        g = c.groupby(b)
        hrs = g["t"].first().index / 3600
        axs[0].plot(hrs, g["depth_1"].median(), color=DAY_COLOR[d])
        axs[1].plot(hrs, g["depth_10"].median(), color=DAY_COLOR[d])
        axs[2].plot(hrs, g["notional_10"].median() / 1e6, color=DAY_COLOR[d])
        axs[3].plot(hrs, (g["best_ask"].median() - g["best_bid"].median()) * 100, color=DAY_COLOR[d])
    for ax, ttl, yl in zip(axs, ("Bid depth, level 1", "Bid depth, levels 1–10",
                                 "Bid notional, levels 1–10", "Spread (median ask − median bid)"),
                           ("shares (5-min median)", "shares (5-min median)", "$ million", "cents")):
        ax.set_title(ttl)
        ax.set_ylabel(yl)
        ax.set_xlabel("hour of day")
        ax.axvspan(9.5, 10, color=GRID, lw=0)
        ax.axvspan(15.5, 16, color=GRID, lw=0)
    legend_days(axs[0], days, pooled=False, fontsize=7)
    save(fig, plots, "A3_intraday_liquidity.png")

    # ---- B. execution ----------------------------------------------------------------------
    rows = []
    for d, c in list(W.items()) + [("pooled", pooled)]:
        for q in qs:
            em = T.execution_metrics(c, q)
            cost = em["cost_bps"]
            rows.append({"date": d, "q": q, "p_full": em["full"].mean(), "mean_F": em["F"].mean(),
                         "p_beyond_best": em["beyond_best"].mean(),
                         "mean_mid_minus_avg_cents": ((c["mid"] - em["avg_price"]) * 100).mean(),
                         "mean_bid_minus_avg_cents": ((c["best_bid"] - em["avg_price"]) * 100).mean(),
                         "cost_mean_bps": cost.mean(), "cost_p50_bps": cost.median(),
                         "cost_p90_bps": cost.quantile(.9), "cost_p99_bps": cost.quantile(.99),
                         "cost_std_bps": cost.std()})
    B = pd.DataFrame(rows)
    tables["B_execution_by_q"] = B

    def per_q_plot(ax, col, ylabel, title):
        for d in days + ["pooled"]:
            s = B[B.date == d]
            ax.plot(s.q, s[col], color=DAY_COLOR.get(d, POOLED), ls="--" if d == "pooled" else "-",
                    marker="o", ms=3)
        ax.set_xlabel("sell quantity q (shares)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    per_q_plot(axs[0], "p_full", "probability", "P(full fill of q against displayed 10 levels)")
    per_q_plot(axs[1], "mean_F", "shares", "Mean executable quantity F(q)")
    axs[1].plot(qs, qs, color=INK2, lw=1, ls=":")
    legend_days(axs[0], days, fontsize=7)
    save(fig, plots, "A4_full_fill_probability.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    per_q_plot(axs[0], "mean_mid_minus_avg_cents", "cents per share", "Mid − average execution price")
    per_q_plot(axs[1], "mean_bid_minus_avg_cents", "cents per share", "Best bid − average execution price")
    legend_days(axs[0], days, fontsize=7)
    save(fig, plots, "B1_avg_price_vs_q.png")

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
    per_q_plot(axs[0], "cost_mean_bps", "bps of mid", "Mean execution cost")
    per_q_plot(axs[1], "cost_p90_bps", "bps of mid", "90th percentile execution cost")
    per_q_plot(axs[2], "p_beyond_best", "fraction", "Fraction needing to sweep beyond best bid")
    legend_days(axs[0], days, fontsize=7)
    save(fig, plots, "B2_B3_cost_and_beyond_best_vs_q.png")

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), sharey=False)
    for ax, q in zip(axs, SHOW_Q):
        allc = T.execution_metrics(pooled, q)["cost_bps"]
        bins = np.linspace(0, allc.quantile(.995), 60)
        for d in days:
            ax.hist(T.execution_metrics(W[d], q)["cost_bps"], bins=bins, density=True, histtype="step",
                    color=DAY_COLOR[d], lw=1.6)
        ax.set_title(f"Cost distribution, q = {q}")
        ax.set_xlabel("bps of mid")
        ax.set_yticks([])
    legend_days(axs[0], days, pooled=False, fontsize=7)
    save(fig, plots, "B4_cost_distributions.png")

    # ---- C. temporal predictability -------------------------------------------------------------
    acf_rows = []
    series = {}
    for d in days:
        c = W[d]
        for L in T.DEPTH_LEVELS:
            series[(d, f"depth_{L}")] = c[f"depth_{L}"]
            series[(d, f"notional_{L}")] = c[f"notional_{L}"]
        for q in SHOW_Q:
            series[(d, f"cost_bps_{q}")] = T.execution_metrics(c, q)["cost_bps"]
            series[(d, f"d_cost_bps_{q}")] = T.execution_metrics(c, q)["cost_bps"].diff()
        series[(d, "d_mid_bps")] = c["mid"].pct_change() * 1e4
        series[(d, "d_depth_1")] = c["depth_1"].diff()
        series[(d, "d_depth_10")] = c["depth_10"].diff()
        series[(d, "abs_d_mid_bps")] = (c["mid"].pct_change() * 1e4).abs()
    for (d, name), x in series.items():
        a = acf(x)
        acf_rows += [{"date": d, "series": name, "lag": int(k), "acf": v} for k, v in zip(LAGS, a)]
    ACF = pd.DataFrame(acf_rows)
    tables["C_acf"] = ACF

    def acf_panels(names, titles, fname, ncol=4):
        fig, axs = plt.subplots(1, len(names), figsize=(3.5 * len(names), 3.1), sharey=True)
        for ax, n, ttl in zip(np.atleast_1d(axs), names, titles):
            for d in days:
                s = ACF[(ACF.date == d) & (ACF.series == n)]
                ax.plot(s.lag, s.acf, color=DAY_COLOR[d])
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(ttl)
            ax.set_xlabel("lag (s)")
        np.atleast_1d(axs)[0].set_ylabel("autocorrelation")
        legend_days(np.atleast_1d(axs)[0], days, pooled=False, fontsize=7, loc="lower left")
        save(fig, plots, fname)

    acf_panels([f"depth_{L}" for L in T.DEPTH_LEVELS], [f"Depth, levels 1–{L}" for L in T.DEPTH_LEVELS],
               "C1_acf_depth.png")
    acf_panels([f"notional_{L}" for L in T.DEPTH_LEVELS], [f"Notional, levels 1–{L}" for L in T.DEPTH_LEVELS],
               "C2_acf_notional.png")
    acf_panels([f"cost_bps_{q}" for q in SHOW_Q], [f"Execution cost (bps), q = {q}" for q in SHOW_Q],
               "C3_acf_cost.png")
    acf_panels(["d_mid_bps", "abs_d_mid_bps", "d_depth_1", "d_cost_bps_1000"],
               ["1-s mid change (bps)", "|1-s mid change|", "1-s change in level-1 depth",
                "1-s change in cost, q = 1000"], "C4_acf_changes.png")

    # mid-change distribution by horizon (cents; prices move on a half-cent mid grid)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    dist_rows = []
    for ax, h in zip(axs, SHOW_H):
        edges = np.arange(-15.25, 15.26, 0.5)
        for d in days:
            x = TG[d][h]["dmid"] * 100
            ax.hist(x.clip(-15, 15), bins=edges, density=True, histtype="step", color=DAY_COLOR[d], lw=1.4)
        ax.set_yscale("log")
        ax.set_title(f"Mid change over h = {h} s")
        ax.set_xlabel("cents")
    for d in days:
        for h in T.HORIZONS:
            x = TG[d][h]["dmid_bps"].dropna()
            dist_rows.append({"date": d, "h": h, "p_zero": (x == 0).mean(), "mean_bps": x.mean(),
                              "std_bps": x.std(), "p01": x.quantile(.01), "p99": x.quantile(.99)})
    tables["C_mid_change_by_h"] = pd.DataFrame(dist_rows)
    legend_days(axs[0], days, pooled=False, fontsize=7)
    save(fig, plots, "C5_mid_change_distribution.png")

    # executable-liquidity change by horizon (pooled dev days), log ratio of depth
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, (col, ttl) in zip(axs, (("depth_1", "level-1 bid depth"), ("depth_10", "10-level bid depth"),
                                    ("F_1500", "executable quantity F(1500)"))):
        for hc, h in zip(H_COLORS, SHOW_H):
            fut = np.concatenate([TG[d][h][f"f_{col}"].to_numpy() for d in days])
            now = np.concatenate([W[d][col].to_numpy() for d in days])
            r = np.log(fut / now)
            r = r[np.isfinite(r)]
            ax.hist(r.clip(-2, 2), bins=np.linspace(-2, 2, 81), density=True, histtype="step", color=hc, lw=1.6,
                    label=f"h = {h} s")
        ax.set_yscale("log")
        ax.set_title(f"log change in {ttl}, pooled")
        ax.set_xlabel("log(future / now)")
    axs[0].legend(fontsize=7)
    save(fig, plots, "C6_liquidity_change_distribution.png")

    # ---- D. value of waiting ---------------------------------------------------------------------
    rows = []
    gains = {}
    for d in days + ["pooled"]:
        dd = days if d == "pooled" else [d]
        for q in qs:
            for h in T.HORIZONS:
                g, pp, lq, dF, fn, ff = [], [], [], [], [], []
                for x in dd:
                    c, tg = W[x], TG[x][h]
                    gq = T.waiting_benefit_bps(c, tg, q)
                    em = T.execution_metrics(c, q)
                    ok = np.isfinite(gq)
                    g.append(gq[ok])
                    pp.append(-tg["price_part_bps"].to_numpy()[ok])                 # mid move gain
                    lq.append((em["cost_bps"].to_numpy() - tg[f"f_liq_part_bps_{q}"].to_numpy())[ok])
                    has = tg["has_future"].to_numpy()
                    dF.append((tg[f"f_F_{q}"].to_numpy() - em["F"].to_numpy())[has])
                    fn.append(em["full"].to_numpy()[has])
                    ff.append(tg[f"f_full_{q}"].to_numpy()[has] == 1)
                g, pp, lq, dF = map(np.concatenate, (g, pp, lq, dF))
                fn, ff = np.concatenate(fn), np.concatenate(ff)
                gains[(d, q, h)] = g
                rows.append({"date": d, "q": q, "h": h, "n_both_full": g.size,
                             "mean_bps": g.mean(), "std_bps": g.std(), "p_improve": (g > 0).mean(),
                             "p_same": (g == 0).mean(), "p_worse": (g < 0).mean(),
                             "mean_price_part_bps": pp.mean(), "mean_liquidity_part_bps": lq.mean(),
                             "p_full_now": fn.mean(), "p_full_later": ff.mean(),
                             "p_full_now_not_later": (fn & ~ff).mean(), "p_full_later_not_now": (~fn & ff).mean(),
                             "mean_dF": dF.mean(), "p_dF_neg": (dF < 0).mean()})
    D = pd.DataFrame(rows)
    tables["D_value_of_waiting"] = D

    def heat(col, fname, title, cmap, norm=None, fmt="{:.2f}", vmin=None, vmax=None):
        fig, axs = plt.subplots(1, len(days) + 1, figsize=(4.2 * (len(days) + 1), 4.3))
        for ax, d in zip(axs, days + ["pooled"]):
            M = D[D.date == d].pivot(index="q", columns="h", values=col).sort_index(ascending=False)
            im = ax.imshow(M.to_numpy(), aspect="auto", cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(M.columns)), M.columns)
            ax.set_yticks(range(len(M.index)), M.index)
            ax.grid(False)
            for (i, j), v in np.ndenumerate(M.to_numpy()):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.5, color=INK)
            ax.set_title(d)
            ax.set_xlabel("horizon h (s)")
        axs[0].set_ylabel("sell quantity q (shares)")
        fig.colorbar(im, ax=axs, shrink=0.8, pad=0.01)
        fig.suptitle(title)
        fig.savefig(plots / fname, bbox_inches="tight")
        plt.close(fig)

    lim = np.nanmax(np.abs(D["mean_bps"])) or 1
    heat("mean_bps", "D1_waiting_benefit_mean_heatmap.png",
         "Mean benefit of waiting h seconds (bps of mid at t; positive = waiting better; both full fills)",
         DIV, norm=TwoSlopeNorm(0, -lim, lim))
    heat("p_improve", "D2_waiting_p_improve_heatmap.png",
         "P(waiting improves the average execution price)  —  ties are common, see p_same",
         SEQ, vmin=0, vmax=max(D["p_improve"].max(), .5))
    heat("std_bps", "D3_waiting_benefit_std_heatmap.png", "Std of benefit of waiting (bps)", SEQ, vmin=0)

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, q in zip(axs, SHOW_Q):
        for hc, h in zip(H_COLORS, SHOW_H):
            g = gains[("pooled", q, h)]
            ax.hist(g.clip(-10, 10), bins=np.linspace(-10, 10, 81), density=True, histtype="step", color=hc,
                    lw=1.6, label=f"h = {h} s")
        ax.set_yscale("log")
        ax.set_title(f"Benefit of waiting, q = {q} (pooled)")
        ax.set_xlabel("bps of mid at t")
    axs[0].legend(fontsize=7)
    save(fig, plots, "D4_waiting_benefit_distribution.png")

    # ---- 5. persistence baseline -------------------------------------------------------------------
    rows = []
    for d in days + ["pooled"]:
        dd = days if d == "pooled" else [d]
        for h in T.HORIZONS:
            def cat(f):
                return np.concatenate([f(W[x], TG[x][h]) for x in dd])
            for name, f in (("mid_$", lambda c, tg: tg["dmid"]), ("mid_bps", lambda c, tg: tg["dmid_bps"]),
                            ("best_bid_$", lambda c, tg: tg["dbid"])):
                a, r, n = mae_rmse(cat(f))
                rows.append({"date": d, "target": name, "h": h, "q": np.nan, "mae": a, "rmse": r, "n": n})
            for L in T.DEPTH_LEVELS:
                a, r, n = mae_rmse(cat(lambda c, tg, L=L: tg[f"f_depth_{L}"] - c[f"depth_{L}"]))
                lvl = np.concatenate([W[x][f"depth_{L}"] for x in dd])
                rows.append({"date": d, "target": f"depth_{L}", "h": h, "q": np.nan, "mae": a, "rmse": r, "n": n,
                             "target_mean": lvl.mean(), "target_std": lvl.std()})
            for q in qs:
                def em(c):
                    return T.execution_metrics(c, q)
                for name, f in (
                        ("cost_bps_liquidity", lambda c, tg: tg[f"f_cost_bps_{q}"] - em(c)["cost_bps"]),
                        ("cost_bps_vs_mid_t", lambda c, tg: tg[f"f_cost_rel_t_bps_{q}"] - em(c)["cost_bps"]),
                        ("F", lambda c, tg: tg[f"f_F_{q}"] - em(c)["F"]),
                        ("full_fill_misclass", lambda c, tg: np.where(
                            tg["has_future"], (tg[f"f_full_{q}"] == 1) != em(c)["full"], np.nan))):
                    a, r, n = mae_rmse(cat(f))
                    rows.append({"date": d, "target": name, "h": h, "q": q, "mae": a, "rmse": r, "n": n})
    P = pd.DataFrame(rows)
    tables["P_persistence"] = P

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    for d in days + ["pooled"]:
        s = P[(P.date == d) & (P.target == "mid_bps")]
        kw = dict(color=DAY_COLOR.get(d, POOLED), ls="--" if d == "pooled" else "-", marker="o", ms=3)
        axs[0].plot(s.h, s.mae, **kw)
        axs[1].plot(s.h, s.rmse, **kw)
    for ax, m in zip(axs, ("MAE", "RMSE")):
        ax.set_title(f"Persistence {m}: future mid")
        ax.set_xlabel("horizon h (s)")
        ax.set_ylabel("bps")
    legend_days(axs[0], days, fontsize=7)
    save(fig, plots, "P1_persistence_mid.png")

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, L in zip(axs, T.DEPTH_LEVELS):
        for d in days + ["pooled"]:
            s = P[(P.date == d) & (P.target == f"depth_{L}")]
            ax.plot(s.h, s.rmse / s.target_mean, color=DAY_COLOR.get(d, POOLED),
                    ls="--" if d == "pooled" else "-", marker="o", ms=3)
        ax.set_title(f"Persistence RMSE / mean, depth 1–{L}")
        ax.set_xlabel("horizon h (s)")
    legend_days(axs[0], days, fontsize=7)
    save(fig, plots, "P2_persistence_depth.png")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (tgt, ttl) in zip(axs, (("cost_bps_liquidity", "cost vs mid at t+h (liquidity only), RMSE bps"),
                                    ("cost_bps_vs_mid_t", "cost vs mid at t (price + liquidity), RMSE bps"),
                                    ("F", "executable quantity F, MAE shares"))):
        s = P[(P.date == "pooled") & (P.target == tgt)]
        M = s.pivot(index="q", columns="h", values="mae" if tgt == "F" else "rmse").sort_index(ascending=False)
        M.index = M.index.astype(int)
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap=SEQ)
        ax.set_xticks(range(len(M.columns)), M.columns)
        ax.set_yticks(range(len(M.index)), M.index)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(M.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color=INK if v < np.nanmax(M.to_numpy()) * 0.6 else "#ffffff")
        ax.set_title(f"Persistence, pooled: {ttl}")
        ax.set_xlabel("horizon h (s)")
        fig.colorbar(im, ax=ax, shrink=0.8)
    axs[0].set_ylabel("sell quantity q")
    save(fig, plots, "P3_persistence_execution.png")

    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    return tables


def make_tg(c, h):
    return T.make_targets(c, h)


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    ap.add_argument("--out", default="outputs/phase1")
    ap.add_argument("--rebuild", action="store_true", help="rebuild curves even if Parquet exists")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    insp, curves = [], {}
    for date in T.DAYS:
        p = T.curves_path(date)
        need = a.rebuild or not p.exists() or not (out / "inspection.csv").exists()
        if need:
            d = T.load_day(date)
            insp.append(inspect_day(date, d))
            if a.rebuild or not p.exists():
                c = T.build_curves(d.times, d.orderbook.to_numpy(np.int64))
                T.save_curves(c, date)
            del d
        curves[date] = T.load_curves(date)
        print(f"{date}: curves {curves[date].shape}, {p.stat().st_size / 1e6:.1f} MB")
    if insp:
        pd.DataFrame(insp).to_csv(out / "inspection.csv", index=False)
    I = pd.read_csv(out / "inspection.csv")
    grid_q = pd.DataFrame([{
        "date": d, "grid_rows": len(c), "nan_mid": int(c["mid"].isna().sum()), "crossed": int(c["crossed"].sum()),
        "crossed_10to1530": int((c["crossed"] & window(c)).sum()),
        "snap_age_median_s": c["snap_age"].median(), "snap_age_p99_s": c["snap_age"].quantile(.99),
        "snap_age_max_s": c["snap_age"].max(), "min_bid_levels": int(c["n_bid_levels"].min())}
        for d, c in curves.items()])
    grid_q.to_csv(out / "grid_quality.csv", index=False)

    days = {"dev": list(T.DEV_DAYS), "holdout": list(T.HOLDOUT_DAYS), "all": list(T.DAYS)}[a.split]
    sub = out / a.split
    analyse(curves, days, sub)
    json.dump({"split": a.split, "days": days, "analysis_window": T.ANALYSIS_WINDOW,
               "quantities": T.QUANTITIES, "horizons": T.HORIZONS}, open(sub / "meta.json", "w"), indent=1)
    print(I.T.to_string())
    print(grid_q.T.to_string())
    print("wrote", sub)


if __name__ == "__main__":
    main()
