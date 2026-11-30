"""
Bid-side liquidity diagnostics and impact-persistence study on the LOBSTER AAPL 10-level day.

No TWAP / parent-order execution, forecasting or adaptive execution. See lobster_replay/impact.py
for the model (snapshot-difference approximation, absolute price keys, 10-level censoring).

Usage:
  python run_impact_study.py [--message ...] [--orderbook ...] [--out outputs/lobster_impact] [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from lobster_replay.data import load_lobster
from lobster_replay.impact import PRICE_SCALE, ShadowBook, ask_best, bid_side, sell_cost

DATA = "data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_"
OPEN, CLOSE = 34200.0, 57600.0
SAMPLE_DT = 1.0                                   # descriptive clock-time sample (not an execution interval)
START_FIRST, START_LAST, START_EVERY = 36000.0, 55800.0, 60.0   # 10:00-15:30, excludes first/last 30 min
Q_FRACS = [0.05, 0.10, 0.25, 0.50]
RHOS = [0.0, 0.25, 0.50, 0.75, 1.00]
EDGES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
BINS = ["0-0.1s", "0.1-0.5s", "0.5-1s", "1-2s", "2-5s", "5-10s", "10-30s", "30-60s"]
PROBE_FRACS = [0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00]
STATS = [("min", lambda x: np.min(x)), ("p10", lambda x: np.quantile(x, .1)), ("p25", lambda x: np.quantile(x, .25)),
         ("median", lambda x: np.median(x)), ("p75", lambda x: np.quantile(x, .75)),
         ("p90", lambda x: np.quantile(x, .9)), ("max", lambda x: np.max(x)), ("mean", lambda x: np.mean(x))]

_OB = _T = None
_CFG = {}


def describe(df, cols):
    return pd.DataFrame([{"metric": c, "n": int(df[c].notna().sum()), **{k: f(df[c].dropna().to_numpy()) for k, f in STATS}}
                         for c in cols])


# ------------------------------------------------------------------------------ Part 1
def historical_sample(OB, T):
    grid = np.arange(OPEN + SAMPLE_DT, CLOSE, SAMPLE_DT)
    idx = np.searchsorted(T, grid, side="right") - 1
    rows = OB[idx]
    bp, bs = rows[:, 2::4], rows[:, 3::4].astype(float)
    ap = rows[:, 0::4]
    occ = (bs > 0) & (bp > 0)
    bs = np.where(occ, bs, 0.0)
    cum = np.cumsum(bs, axis=1)
    df = pd.DataFrame({"clock_time": grid, "snapshot_index": idx, "snapshot_time": T[idx]})
    for i in range(10):
        df[f"bid_qty_L{i + 1}"] = bs[:, i]
    for k in (1, 2, 3, 5, 10):
        df[f"D{k}"] = cum[:, k - 1]
    df["n_bid_levels_occupied"] = occ.sum(axis=1)
    df["best_bid"] = bp[:, 0] / PRICE_SCALE
    df["best_ask"] = ap[:, 0] / PRICE_SCALE
    df["spread"] = df.best_ask - df.best_bid
    df["mid"] = 0.5 * (df.best_ask + df.best_bid)
    df["spread_ticks"] = np.round(df.spread / 0.01)
    df["bid_price_range_10lvl"] = (bp[:, 0] - np.where(occ, bp, bp[:, :1]).min(axis=1)) / PRICE_SCALE
    return df


def executed_volume(msg):
    m = msg[(msg.time >= OPEN) & (msg.time <= CLOSE)]
    out = {}
    for t, name in [(4, "visible_execution"), (5, "hidden_execution")]:
        g = m[m.event_type == t]
        out[name] = {"messages": int(len(g)), "shares": int(g["size"].sum()),
                     "shares_per_s": float(g["size"].sum() / (CLOSE - OPEN)),
                     # direction is the side of the RESTING order: +1 buy limit hit by a seller
                     "seller_initiated_shares(direction=+1)": int(g.loc[g.direction == 1, "size"].sum()),
                     "buyer_initiated_shares(direction=-1)": int(g.loc[g.direction == -1, "size"].sum())}
    out["note"] = ("captured execution proxy from the LOBSTER message file: visible executions (type 4) and "
                   "hidden executions (type 5) reported separately; not guaranteed to equal market-wide volume")
    return out


# ------------------------------------------------------------------------------ Part 4/5
def _init(OB, T, cfg):
    global _OB, _T, _CFG
    _OB, _T, _CFG = OB, T, cfg


def _hist_metrics(sb, j):
    hp = np.array(sorted(sb.H, reverse=True), dtype=np.int64)
    hq = np.array([sb.H[p] for p in hp], dtype=float)
    ask = ask_best(_OB[j])
    return hp, hq, ask


def _record(sb, j, ts, label, el, Q, summ, levels, costs):
    hp, hq, ask = _hist_metrics(sb, j)
    hist_tot, hist_best = hq.sum(), int(hp[0])
    hist_mid = 0.5 * (hist_best + ask)
    for rho in RHOS:
        sp, sq = sb.book(rho)
        cum = np.cumsum(sq)
        tot = float(sq.sum())
        sbest = int(sp[0]) if len(sp) else np.nan
        smid = 0.5 * (sbest + ask) if len(sp) else np.nan
        summ.append({"Q": Q, "rho": rho, "start_time": ts, "bin": label, "elapsed_s": el, "snapshot_index": j,
                     "n_subsequent_snapshots": sb.k, "n_sim_levels": len(sp),
                     "sim_best_bid": sbest / PRICE_SCALE, "hist_best_bid": hist_best / PRICE_SCALE,
                     "sim_best_bid_size": float(sq[0]) if len(sq) else 0.0, "hist_best_bid_size": float(hq[0]),
                     **{f"sim_D{k}": float(cum[min(k, len(cum)) - 1]) if len(cum) else 0.0 for k in (1, 2, 5, 10)},
                     **{f"hist_D{k}": float(hq[:k].sum()) for k in (1, 2, 5, 10)},
                     "sim_total_depth": tot, "hist_total_depth": float(hist_tot),
                     "depth_diff": float(hist_tot - tot), "depth_deficit_pct": 100 * (hist_tot - tot) / hist_tot,
                     "hist_best_ask": ask / PRICE_SCALE, "hist_mid": hist_mid / PRICE_SCALE,
                     "sim_mid": smid / PRICE_SCALE, "d_best_bid_ticks": (sbest - hist_best) / 100,
                     "d_mid_ticks": (smid - hist_mid) / 100})
        for i, (p, x) in enumerate(zip(sp, sq)):
            levels.append((Q, rho, ts, label, i + 1, int(p), float(x), int(sb.H[int(p)])))
        for q in _CFG["probes"]:
            f, u, pr = sell_cost(sp, sq, q)
            costs.append((Q, rho, ts, label, q, f, u, (f * hist_mid - pr) / (f * hist_mid) * 1e4 if f > 0 else np.nan))


def start_task(ts):
    OB, T = _OB, _T
    j0 = int(np.searchsorted(T, ts, side="right") - 1)
    p0, s0, full0 = bid_side(OB[j0])
    summ, levels, costs, shocks, cens = [], [], [], [], []
    ask0 = ask_best(OB[j0])
    mid0 = 0.5 * (int(p0[0]) + ask0)
    for q in _CFG["probes"]:                                    # pre-shock historical execution cost
        f, u, pr = sell_cost(p0, s0.astype(float), q)
        costs.append((0, np.nan, ts, "pre_shock", q, f, u, (f * mid0 - pr) / (f * mid0) * 1e4 if f > 0 else np.nan))
    for Q in _CFG["Q"]:
        sb, fills, unfilled = ShadowBook.after_sell(p0, s0, full0, Q)
        shocks.append({"Q": Q, "start_time": ts, "snapshot_index": j0, "filled": Q - unfilled, "unfilled": unfilled,
                       "levels_hit": len(fills), "levels_fully_consumed": sum(fills[p] == dict(zip(p0, s0))[p] for p in fills),
                       "hist_D10": int(s0.sum()), "fill_frac_of_visible_depth": (Q - unfilled) / s0.sum(),
                       "fills_by_price": json.dumps({str(k / PRICE_SCALE): v for k, v in fills.items()})})
        _record(sb, j0, ts, "immediate", 0.0, Q, summ, levels, costs)
        e, j, n = 0, j0 + 1, len(T)
        jcur = j0
        while j < n and T[j] - ts <= EDGES[-1]:
            el = T[j] - ts
            while e < len(EDGES) and el > EDGES[e]:
                _record(sb, jcur, ts, BINS[e], EDGES[e], Q, summ, levels, costs); e += 1
            p, s, full = bid_side(OB[j])
            sb.step(p, s, full)
            jcur = j; j += 1
        while e < len(EDGES):
            _record(sb, jcur, ts, BINS[e], EDGES[e], Q, summ, levels, costs); e += 1
        cens.append({"Q": Q, "start_time": ts, "n_snapshots_60s": sb.k, "prices_entering_range": sb.n_enter,
                     "prices_reappearing_after_unobserved": sb.n_reappear, "prices_leaving_range": sb.n_leave,
                     "prices_leaving_with_deficit": sb.n_leave_with_deficit,
                     "censored_deficit_shares": sb.censored_deficit_total, "initial_deficit_shares": Q - unfilled,
                     "visible_deficit_at_60s": int(sum(sb.deficit().values()))})
    return summ, levels, costs, shocks, cens


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default=DATA + "message_10.csv")
    ap.add_argument("--orderbook", default=DATA + "orderbook_10.csv")
    ap.add_argument("--out", default="outputs/lobster_impact")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_lobster(a.message, a.orderbook, n_levels=10)
    OB, T = data.orderbook.to_numpy(np.int64), data.times

    hist = historical_sample(OB, T)
    hist.to_csv(out / "historical_snapshot_depth.csv.gz", index=False, compression="gzip")
    cols = ["D1"] + [f"D{k}" for k in (2, 3, 5, 10)] + [f"bid_qty_L{i}" for i in range(1, 11)] + \
        ["best_bid", "best_ask", "spread", "spread_ticks", "mid", "n_bid_levels_occupied", "bid_price_range_10lvl"]
    describe(hist, cols).to_csv(out / "historical_liquidity_summary.csv", index=False)
    vol = executed_volume(data.messages)

    med10 = float(np.median(hist.D10))
    Qs = [int(round(f * med10)) for f in Q_FRACS]
    probes = sorted({int(round(f * med10)) for f in PROBE_FRACS} | set(Qs))
    starts = list(np.arange(START_FIRST, START_LAST + 1e-9, START_EVERY))
    cfg = {"Q": Qs, "probes": probes}
    with Pool(a.workers, initializer=_init, initargs=(OB, T, cfg)) as pool:
        res = pool.map(start_task, starts, chunksize=4)
    summ = pd.DataFrame([x for r in res for x in r[0]])
    levels = pd.DataFrame([x for r in res for x in r[1]],
                          columns=["Q", "rho", "start_time", "bin", "level", "price", "sim_qty", "hist_qty_at_price"])
    levels["price"] = levels.price / PRICE_SCALE
    costs = pd.DataFrame([x for r in res for x in r[2]],
                         columns=["Q", "rho", "start_time", "bin", "probe_qty", "filled", "unfilled", "cost_bps_vs_hist_mid"])
    shocks = pd.DataFrame([x for r in res for x in r[3]])
    cens = pd.DataFrame([x for r in res for x in r[4]])
    summ.to_csv(out / "impact_recovery_per_start.csv.gz", index=False, compression="gzip")
    levels.to_csv(out / "simulated_book_levels.csv.gz", index=False, compression="gzip")
    costs.to_csv(out / "execution_costs.csv.gz", index=False, compression="gzip")
    shocks.to_csv(out / "initial_shocks.csv", index=False)
    cens.to_csv(out / "observability_censoring.csv", index=False)

    order = ["immediate"] + BINS
    metrics = ["sim_total_depth", "hist_total_depth", "depth_diff", "depth_deficit_pct", "sim_best_bid_size",
               "hist_best_bid_size", "sim_D1", "sim_D2", "sim_D5", "sim_D10", "d_best_bid_ticks", "d_mid_ticks"]
    rows = []
    for (Q, rho, b), g in summ.groupby(["Q", "rho", "bin"]):
        r = {"Q": Q, "rho": rho, "bin": b, "bin_order": order.index(b), "n_starts": len(g)}
        for m in metrics:
            x = g[m].dropna().to_numpy()
            r.update({f"{m}_{k}": f(x) for k, f in [("p10", lambda v: np.quantile(v, .1)), ("p25", lambda v: np.quantile(v, .25)),
                                                   ("median", np.median), ("p75", lambda v: np.quantile(v, .75)),
                                                   ("p90", lambda v: np.quantile(v, .9)), ("mean", np.mean)]})
        rows.append(r)
    R = pd.DataFrame(rows).sort_values(["Q", "rho", "bin_order"])
    R.to_csv(out / "impact_recovery_summary.csv", index=False)
    cost_sum = costs.groupby(["Q", "rho", "bin", "probe_qty"], dropna=False).agg(
        n=("cost_bps_vs_hist_mid", "size"), cost_bps_median=("cost_bps_vs_hist_mid", "median"),
        cost_bps_p25=("cost_bps_vs_hist_mid", lambda v: v.quantile(.25)), cost_bps_p75=("cost_bps_vs_hist_mid", lambda v: v.quantile(.75)),
        frac_insufficient=("unfilled", lambda v: (v > 0).mean())).reset_index()
    cost_sum.to_csv(out / "execution_cost_summary.csv", index=False)

    meta = {"data": {"message": a.message, "orderbook": a.orderbook, "rows": len(T), "time_range": [float(T[0]), float(T[-1])]},
            "historical_sample": f"uniform clock time every {SAMPLE_DT}s from {OPEN + SAMPLE_DT} to {CLOSE} ({len(hist)} samples); "
                                 "book = last snapshot at or before each sample time",
            "median_D10_shares": med10, "Q_fracs_of_median_D10": Q_FRACS, "Q_shares": Qs, "probe_qty": probes,
            "rhos": RHOS, "elapsed_bins": BINS, "bin_state": "book state at the right edge of each bin (last snapshot <= edge)",
            "starts": {"first": START_FIRST, "last": START_LAST, "every_s": START_EVERY, "n": len(starts),
                       "rule": "once per minute 10:00-15:30 (first and last 30 minutes excluded)"},
            "executed_volume": vol, "displayed_bid_volume_note": "displayed bid-side volume = shares resting at the 10 visible bid levels (D10)",
            "censoring_totals": cens[["prices_entering_range", "prices_reappearing_after_unobserved", "prices_leaving_range",
                                      "prices_leaving_with_deficit", "censored_deficit_shares", "initial_deficit_shares",
                                      "visible_deficit_at_60s"]].sum().to_dict(),
            "runtime_s": time.time() - t0, "workers": a.workers}
    (out / "study_config.json").write_text(json.dumps(meta, indent=2, default=float))
    plots(hist, R, levels, cost_sum, Qs, out)
    print(json.dumps({k: meta[k] for k in ("median_D10_shares", "Q_shares", "probe_qty", "starts", "censoring_totals", "runtime_s")},
                     indent=2, default=float))


def plots(hist, R, levels, cost_sum, Qs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"
    order = ["immediate"] + BINS
    xs = np.arange(len(order))
    rc = {r: plt.cm.viridis(i / (len(RHOS) - 1)) for i, r in enumerate(RHOS)}

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, c in zip(axs, ["D1", "D5", "D10"]):
        ax.hist(hist[c], bins=80, color="C0", alpha=0.8)
        for q, ls in [(0.1, ":"), (0.5, "--"), (0.9, ":")]:
            ax.axvline(hist[c].quantile(q), color="k", ls=ls, lw=1)
        ax.set(title=f"{c} (shares), 1-s clock sample", xlabel="shares")
    fig.tight_layout(); fig.savefig(fd / "1_hist_D1_D5_D10.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    L = np.arange(1, 11)
    q = {k: [hist[f"bid_qty_L{i}"].quantile(k) for i in L] for k in (0.1, 0.25, 0.5, 0.75, 0.9)}
    ax.fill_between(L, q[0.1], q[0.9], alpha=0.2, label="p10-p90"); ax.fill_between(L, q[0.25], q[0.75], alpha=0.35, label="p25-p75")
    ax.plot(L, q[0.5], "o-", label="median"); ax.set(xlabel="bid level (occupied-price rank)", ylabel="shares",
                                                     title="Displayed quantity by bid level"); ax.set_xticks(L); ax.legend()
    fig.tight_layout(); fig.savefig(fd / "2_level_quantity_percentiles.png", dpi=130); plt.close(fig)

    for name, m, ylab in [("3_recovery_total_depth", "depth_deficit_pct", "historical − simulated total depth (% of historical)"),
                          ("5a_best_bid_change", "d_best_bid_ticks", "simulated − historical best bid (ticks)"),
                          ("5b_mid_change", "d_mid_ticks", "simulated − historical mid (ticks)")]:
        fig, axs = plt.subplots(1, len(Qs), figsize=(4.6 * len(Qs), 3.8), sharey=True)
        for ax, Q in zip(axs, Qs):
            for rho in RHOS:
                g = R[(R.Q == Q) & (R.rho == rho)].set_index("bin").loc[order]
                ax.plot(xs, g[f"{m}_median"], "o-", ms=3, color=rc[rho], label=f"ρ={rho}")
                ax.fill_between(xs, g[f"{m}_p25"], g[f"{m}_p75"], color=rc[rho], alpha=0.15)
            ax.axhline(0, color="k", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels(order, rotation=60, fontsize=7)
            ax.set_title(f"Q = {Q:,} shares", fontsize=10)
        axs[0].set_ylabel(ylab, fontsize=8); axs[0].legend(fontsize=7)
        fig.suptitle("Median and p25–p75 across starting times (elapsed since the shock)"); fig.tight_layout()
        fig.savefig(fd / f"{name}.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, len(Qs), figsize=(4.6 * len(Qs), 3.8))
    for ax, Q in zip(axs, Qs):
        g = R[(R.Q == Q) & (R.rho == 0.0)].set_index("bin").loc[order]
        ax.plot(xs, g.hist_total_depth_median, "k--", label="historical")
        for rho in RHOS:
            g = R[(R.Q == Q) & (R.rho == rho)].set_index("bin").loc[order]
            ax.plot(xs, g.sim_total_depth_median, "o-", ms=3, color=rc[rho], label=f"simulated ρ={rho}")
            ax.fill_between(xs, g.sim_total_depth_p25, g.sim_total_depth_p75, color=rc[rho], alpha=0.1)
        ax.set_xticks(xs); ax.set_xticklabels(order, rotation=60, fontsize=7); ax.set_title(f"Q = {Q:,}", fontsize=10)
    axs[0].set_ylabel("total visible bid depth (shares)"); axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(fd / "3b_total_depth_sim_vs_hist.png", dpi=130); plt.close(fig)

    Qm = Qs[2]
    sel = ["immediate", "1-2s", "10-30s", "30-60s"]
    fig, axs = plt.subplots(1, len(sel), figsize=(4.6 * len(sel), 3.8), sharey=True)
    lv = levels[levels.Q == Qm]
    for ax, b in zip(axs, sel):
        g = lv[lv.bin == b]
        hq = g[g.rho == 0.0].groupby("level").sim_qty.median()
        ax.plot(hq.index, hq.values, "k--", label="historical (ρ=0 book)")
        for rho in RHOS[1:]:
            s = g[g.rho == rho].groupby("level").sim_qty.median()
            ax.plot(s.index, s.values, "o-", ms=3, color=rc[rho], label=f"ρ={rho}")
        ax.set(title=f"{b}", xlabel="simulated bid level (price rank)"); ax.set_xticks(range(1, 11))
    axs[0].set_ylabel(f"median quantity (shares), Q={Qm:,}"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "4_per_level_quantities.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    pre = cost_sum[cost_sum.bin == "pre_shock"].sort_values("probe_qty")
    for ax, b in zip(axs, ["immediate", "1-2s", "10-30s"]):
        ax.plot(pre.probe_qty, pre.cost_bps_median, "k--", lw=2, label="pre-shock historical")
        for rho in RHOS:
            g = cost_sum[(cost_sum.Q == Qm) & (cost_sum.rho == rho) & (cost_sum.bin == b)].sort_values("probe_qty")
            ax.plot(g.probe_qty, g.cost_bps_median, "o-", ms=3, color=rc[rho], label=f"ρ={rho}")
        ax.set(title=f"post-impact book at {b} (Q={Qm:,})", xlabel="probe sell quantity (shares)")
    axs[0].set_ylabel("median cost vs historical mid (bps)"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "6_execution_cost_curves.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
