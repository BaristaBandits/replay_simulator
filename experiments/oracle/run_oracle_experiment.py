"""Perfect-foresight oracle vs TWAP on the three development days (rho = 0, T = 10 s, dt = 1 s).

THE ORACLE IS A NON-CAUSAL BENCHMARK: it sees every decision snapshot of the window in advance.

    python experiments/oracle/run_oracle_experiment.py

Both strategies run through the unchanged replay simulator (lobster_replay.runner.run_trajectory)
on identical starting windows and decision timestamps. The held-out test days are never loaded.
Writes experiments/oracle/results/ and experiments/oracle/plots/.
"""
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay import targets as T  # noqa: E402
from lobster_replay.evaluation import block_bootstrap_mean  # noqa: E402
from lobster_replay.runner import run_trajectory, validate_starts  # noqa: E402
from lobster_replay.simulation import starting_times  # noqa: E402
from lobster_replay.strategies import make_strategy  # noqa: E402
from oracle import ORACLE_LABEL, OracleSchedule, decision_books, oracle_schedule  # noqa: E402

NS = list(range(800, 1501, 100))
HORIZON, DT, RHO = 10, 1, 0.0
DAYS = list(T.DEV_DAYS)                                      # never the held-out days
RES, PLOTS = HERE / "results", HERE / "plots"
BLOCK = 10                                                   # windows per bootstrap block

INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
DAY_C = dict(zip(DAYS, ("#257de0", "#f47230", "#00b894")))
TWAP_C, ORACLE_C = "#257de0", "#f47230"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRIDC, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False})


# ------------------------------------------------------------------------------------------ run
def run_day(date):
    d = T.load_day(date)
    ob, times = d.orderbook.to_numpy(np.int64), d.times
    del d
    valid, excluded = validate_starts(times, starting_times(), [HORIZON])
    traj, kids = [], []
    for N in NS:
        for s in valid:
            books = decision_books(ob, times, s, HORIZON, DT)
            sched, planned, _ = oracle_schedule(books, N)
            for name, strat in (("twap", make_strategy({"name": "twap"})), ("oracle", OracleSchedule(sched))):
                summ, ch, _, _ = run_trajectory(ob, times, s, N, HORIZON, DT, RHO, strat, f"{date}|{name}|{N}|{s:.0f}")
                row = {"day": date, "strategy": name, **summ}
                if name == "oracle":
                    row["planned_proceeds"] = planned / 1e4
                    row["window_visible_depth"] = int(sum(int(x.sum()) for _, x in books))
                traj.append(row)
                kids += [{"day": date, "strategy": name, "N": N, "starting_time": s,
                          **{k: c[k] for k in ("decision_index", "decision_time", "requested_quantity",
                                               "filled_quantity", "unfilled_quantity", "best_bid_price",
                                               "best_bid_size", "top10_bid_depth", "proceeds", "levels_touched",
                                               "shares_beyond_best_bid", "average_execution_price")}} for c in ch]
    return traj, kids, {"date": date, "n_valid": len(valid), "excluded": excluded}


def paired(traj):
    """One row per (day, N, window) with TWAP and oracle side by side."""
    keys = ["day", "N", "starting_time"]
    cols = ["total_proceeds", "total_filled", "completion_rate", "fully_completed", "is_parent_bps",
            "is_exec_bps", "average_execution_price", "n_children_traded", "shares_beyond_best_bid"]
    tw = traj[traj.strategy == "twap"].set_index(keys)[cols + ["arrival_mid", "terminal_mid"]]
    orc = traj[traj.strategy == "oracle"].set_index(keys)[cols + ["planned_proceeds", "window_visible_depth"]]
    p = tw.add_prefix("twap_").join(orc.add_prefix("oracle_")).reset_index()
    p["both_complete"] = p.twap_fully_completed & p.oracle_fully_completed
    p["extra_usd"] = p.oracle_total_proceeds - p.twap_total_proceeds
    p["arrival_notional"] = p.N * p.twap_arrival_mid
    p["extra_bps"] = 1e4 * p.extra_usd / p.arrival_notional
    return p.sort_values(keys).reset_index(drop=True)


def summarise(p, kids):
    rows = []
    groups = [(d, N, p[(p.day == d) & (p.N == N)]) for d in DAYS for N in NS] + \
             [("all days", N, p[p.N == N]) for N in NS]
    for day, N, g in groups:
        c = g[g.both_complete].sort_values(["day", "starting_time"])
        lo, hi = block_bootstrap_mean(c.extra_bps.to_numpy(), BLOCK, 2000, 0) if len(c) else (np.nan, np.nan)
        ko = kids[(kids.N == N) & (kids.strategy == "oracle") & ((kids.day == day) if day != "all days" else True)]
        kt = kids[(kids.N == N) & (kids.strategy == "twap") & ((kids.day == day) if day != "all days" else True)]
        q = ko.requested_quantity.to_numpy()
        active = ko.groupby(["day", "starting_time"]).requested_quantity.apply(lambda x: (x > 0).sum())
        rows.append({
            "day": day, "N": N, "n_windows": len(g), "n_both_complete": len(c),
            "n_twap_incomplete": int((~g.twap_fully_completed).sum()),
            "n_oracle_incomplete": int((~g.oracle_fully_completed).sum()),
            # both-complete pairs only: equal executed quantity N
            "twap_proceeds_mean": c.twap_total_proceeds.mean(), "oracle_proceeds_mean": c.oracle_total_proceeds.mean(),
            "extra_usd_mean": c.extra_usd.mean(), "extra_usd_median": c.extra_usd.median(),
            "extra_usd_p10": c.extra_usd.quantile(.1), "extra_usd_p90": c.extra_usd.quantile(.9),
            "extra_usd_min": c.extra_usd.min(),
            "extra_bps_mean": c.extra_bps.mean(), "extra_bps_median": c.extra_bps.median(),
            "extra_bps_ci95_low": lo, "extra_bps_ci95_high": hi,
            "extra_bps_p10": c.extra_bps.quantile(.1), "extra_bps_p90": c.extra_bps.quantile(.9),
            "pct_oracle_strictly_better": 100 * (c.extra_usd > 1e-9).mean(),
            "twap_is_parent_bps": c.twap_is_parent_bps.mean(), "oracle_is_parent_bps": c.oracle_is_parent_bps.mean(),
            "twap_is_exec_bps": c.twap_is_exec_bps.mean(), "oracle_is_exec_bps": c.oracle_is_exec_bps.mean(),
            # all windows
            "twap_completion_rate": g.twap_completion_rate.mean(), "oracle_completion_rate": g.oracle_completion_rate.mean(),
            "twap_full_completion_pct": 100 * g.twap_fully_completed.mean(),
            "oracle_full_completion_pct": 100 * g.oracle_fully_completed.mean(),
            # child-order distribution (oracle); TWAP children are N/10 by construction
            "twap_child_qty": float(kt.requested_quantity.mean()),
            "oracle_child_qty_p50": float(np.median(q)), "oracle_child_qty_p90": float(np.quantile(q, .9)),
            "oracle_child_qty_max": int(q.max()), "oracle_share_zero_children": float((q == 0).mean()),
            "oracle_active_children_mean": float(active.mean()),
            "oracle_share_volume_last_decision": float(ko[ko.decision_index == 9].requested_quantity.sum() / q.sum()),
            "twap_frac_beyond_best": float(kt.shares_beyond_best_bid.sum() / kt.filled_quantity.sum()),
            "oracle_frac_beyond_best": float(ko.shares_beyond_best_bid.sum() / ko.filled_quantity.sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- plots
def _per_day(ax, S, col, label=None, style="-", color=None, marker="o"):
    for d in DAYS:
        g = S[S.day == d]
        ax.plot(g.N, g[col], color=color or DAY_C[d], ls=style, marker=marker, ms=3, lw=1.5,
                label=(f"{d}" if label is None else f"{label}, {d}"))
    g = S[S.day == "all days"]
    ax.plot(g.N, g[col], color=INK, ls=style, marker="s", ms=4, lw=2.4,
            label=("all days" if label is None else f"{label}, all days"))


def plots(S, p, kids):
    PLOTS.mkdir(parents=True, exist_ok=True)
    tag = "Oracle = perfect foresight (non-causal). Both-complete windows only."

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    _per_day(axs[0], S, "extra_usd_mean")
    _per_day(axs[1], S, "extra_bps_mean")
    a = S[S.day == "all days"]
    axs[1].fill_between(a.N, a.extra_bps_ci95_low, a.extra_bps_ci95_high, color=INK, alpha=.12, lw=0,
                        label="all days, 95% block-bootstrap CI")
    axs[0].set_ylabel("mean extra proceeds over TWAP ($)")
    axs[1].set_ylabel("mean extra proceeds over TWAP (bps of arrival notional)")
    for ax in axs:
        ax.set_xlabel("parent quantity N (shares)")
        ax.set_ylim(bottom=0)
    axs[1].legend(fontsize=7)
    fig.suptitle(f"Oracle advantage over TWAP. {tag}", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PLOTS / "1_extra_proceeds_vs_N.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, d in zip(axs, DAYS):
        g = S[S.day == d]
        ax.plot(g.N, g.twap_proceeds_mean / 1e3, color=TWAP_C, marker="o", ms=3, label="TWAP")
        ax.plot(g.N, g.oracle_proceeds_mean / 1e3, color=ORACLE_C, marker="o", ms=3, label=ORACLE_LABEL)
        ax.set_title(d)
        ax.set_xlabel("parent quantity N (shares)")
    axs[0].set_ylabel("mean total proceeds ($ thousands)")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Total execution proceeds per parent order (the curves nearly coincide at this scale). {tag}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "2_total_proceeds_vs_N.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (col, ttl) in zip(axs, (("is_parent_bps", "Implementation shortfall, parent (bps)"),
                                    ("is_exec_bps", "Implementation shortfall, executed shares (bps)"))):
        _per_day(ax, S, f"twap_{col}", label="TWAP", style="--", marker=".")
        _per_day(ax, S, f"oracle_{col}", label="oracle")
        ax.set_title(ttl)
        ax.set_xlabel("parent quantity N (shares)")
    axs[0].set_ylabel("mean IS vs arrival mid (bps, positive = cost)")
    axs[1].legend(fontsize=6, ncol=2)
    fig.suptitle(f"Dashed = TWAP, solid = oracle; colour = day, black = all days. {tag}", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "3_implementation_shortfall_vs_N.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    _per_day(axs[0], S, "twap_full_completion_pct", label="TWAP", style="--", marker=".")
    _per_day(axs[0], S, "oracle_full_completion_pct", label="oracle")
    _per_day(axs[1], S, "twap_completion_rate", label="TWAP", style="--", marker=".")
    _per_day(axs[1], S, "oracle_completion_rate", label="oracle")
    axs[0].set_ylabel("windows fully completed (%)")
    axs[1].set_ylabel("mean completion rate (filled / N)")
    for ax in axs:
        ax.set_xlabel("parent quantity N (shares)")
    axs[1].legend(fontsize=6, ncol=2)
    fig.suptitle("Completion, all windows (dashed = TWAP, solid = oracle)", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "4_completion_vs_N.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    ko = kids[kids.strategy == "oracle"]
    data = [ko[ko.N == N].requested_quantity.to_numpy() for N in NS]
    axs[0].boxplot(data, positions=NS, widths=50, whis=(5, 95), showfliers=False,
                   medianprops={"color": ORACLE_C, "lw": 2}, boxprops={"color": INK2}, whiskerprops={"color": INK2},
                   capprops={"color": INK2})
    axs[0].plot(NS, np.array(NS) / 10, color=TWAP_C, marker="o", ms=3, label="TWAP child (N/10)")
    axs[0].set_xticks(NS, NS)
    axs[0].set_ylabel("child order quantity (shares)")
    axs[0].set_title("Oracle child sizes, all days (box: IQR, whiskers: 5-95%)")
    axs[0].legend(fontsize=7)
    _per_day(axs[1], S, "oracle_active_children_mean")
    axs[1].axhline(10, color=TWAP_C, lw=1, ls="--", label="TWAP (always 10)")
    axs[1].set_ylabel("non-zero oracle children per window (of 10)")
    axs[1].legend(fontsize=7)
    _per_day(axs[2], S, "oracle_child_qty_p90")
    axs[2].set_ylabel("90th percentile oracle child size (shares)")
    for ax in axs:
        ax.set_xlabel("parent quantity N (shares)")
    fig.suptitle("Distribution of child order quantities", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "5_child_quantity_distribution.png")
    plt.close(fig)

    # per-window distribution of the advantage
    fig, ax = plt.subplots(figsize=(7, 3.8))
    c = p[p.both_complete]
    for k, d in enumerate(DAYS):
        g = [c[(c.day == d) & (c.N == N)].extra_bps.to_numpy() for N in NS]
        ax.boxplot(g, positions=np.array(NS) + (k - 1) * 25, widths=22, whis=(5, 95), showfliers=False,
                   medianprops={"color": DAY_C[d], "lw": 2}, boxprops={"color": DAY_C[d]},
                   whiskerprops={"color": DAY_C[d]}, capprops={"color": DAY_C[d]})
        ax.plot([], [], color=DAY_C[d], label=d)
    ax.set_xticks(NS, NS)
    ax.set_xlabel("parent quantity N (shares)")
    ax.set_ylabel("extra proceeds over TWAP (bps)")
    ax.set_title("Per-window oracle advantage (box: IQR, whiskers: 5-95%)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "6_extra_bps_distribution.png")
    plt.close(fig)


def example_plots(p, kids, N=1200, day=DAYS[2]):
    """Three windows: small, median and large oracle advantage."""
    c = p[(p.day == day) & (p.N == N) & p.both_complete].sort_values("extra_bps").reset_index(drop=True)
    picks = [c.iloc[int(len(c) * f)] for f in (0.1, 0.5, 0.97)]
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    for j, r in enumerate(picks):
        k = kids[(kids.day == day) & (kids.N == N) & (kids.starting_time == r.starting_time)]
        tw, orc = k[k.strategy == "twap"].sort_values("decision_index"), k[k.strategy == "oracle"].sort_values("decision_index")
        x = tw.decision_index.to_numpy()
        ax = axs[0, j]
        ax.plot(x, tw.best_bid_price, color=INK, marker="o", ms=3, label="best bid")
        lo = orc.average_execution_price.to_numpy()
        ax.scatter(x[orc.requested_quantity > 0], lo[orc.requested_quantity.to_numpy() > 0], color=ORACLE_C, s=18,
                   zorder=3, label="oracle avg fill price")
        ax.scatter(x, tw.average_execution_price, color=TWAP_C, s=12, marker="x", zorder=3, label="TWAP avg fill price")
        hh, mm = divmod(int(r.starting_time) // 60, 60)
        ax.set_title(f"{day} {hh:02d}:{mm:02d}, N={N}: oracle +{r.extra_bps:.2f} bps (+${r.extra_usd:.0f})")
        ax.set_ylabel("price ($)")
        lo_p = min(tw.best_bid_price.min(), np.nanmin(orc.average_execution_price), np.nanmin(tw.average_execution_price))
        hi_p = tw.best_bid_price.max()
        pad = max(0.005, 0.1 * (hi_p - lo_p))
        ax.set_ylim(lo_p - pad, hi_p + pad)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
        ax = axs[1, j]
        ax.bar(x, tw.top10_bid_depth, width=.8, color=GRIDC, label="visible bid depth, 10 levels")
        ax.bar(x, tw.best_bid_size, width=.8, color="#cce3fd", label="best-bid size")
        ax.bar(x - .18, tw.requested_quantity, width=.34, color=TWAP_C, label="TWAP child")
        ax.bar(x + .18, orc.requested_quantity, width=.34, color=ORACLE_C, label="oracle child")
        ax.set_ylim(0, max(orc.requested_quantity.max(), tw.best_bid_size.max()) * 1.6)
        ax.set_xlabel("decision k (seconds after start)")
        ax.set_ylabel("shares")
    axs[0, 0].legend(fontsize=7)
    axs[1, 0].legend(fontsize=7)
    fig.suptitle("Example trajectories (rho = 0). The oracle schedule is non-causal: it uses all 10 future books. "
                 "Depth bars clipped to the plot.", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "7_example_trajectories.png")
    plt.close(fig)
    return [{"day": day, "N": N, "starting_time": float(r.starting_time), "extra_bps": float(r.extra_bps)} for r in picks]


def twap_vs_oracle_plot(p):
    """TWAP and oracle side by side against N (both-complete windows, which is all of them)."""
    c = p[p.both_complete].sort_values(["day", "starting_time"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    for strat, col, lab in (("twap", TWAP_C, "TWAP"), ("oracle", ORACLE_C, "Oracle")):
        m, lo, hi = [], [], []
        for N in NS:
            x = -c[c.N == N][f"{strat}_is_parent_bps"].to_numpy()       # execution price vs arrival mid, bps
            a_, b_ = block_bootstrap_mean(x, BLOCK, 2000, 0)
            m.append(x.mean()); lo.append(a_); hi.append(b_)
        for d, ls in zip(DAYS, (":", "--", "-.")):
            g = c[c.day == d].groupby("N")[f"{strat}_is_parent_bps"].mean()
            ax.plot(NS, -g.loc[NS], color=col, ls=ls, lw=1.2, alpha=.9, label=f"{lab}, {d}")
        ax.fill_between(NS, lo, hi, color=col, alpha=.18, lw=0)
        ax.plot(NS, m, color=col, marker="o", ms=5, lw=2.6, label=f"{lab}, all days (95% CI band)")
        for N, v in zip(NS[::7], m[::7]):
            ax.annotate(f"{v:+.2f}", (N, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7,
                        color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("avg execution price vs arrival mid (bps, higher = better)")
    ax.set_title("Execution quality (= minus implementation shortfall)")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax = axs[1]
    g = c.groupby("N").extra_usd
    ax.bar(NS, g.mean().loc[NS], width=60, color=ORACLE_C, label="mean")
    ax.plot(NS, g.median().loc[NS], color=INK, marker="o", ms=4, lw=1.5, label="median")
    ax.plot(NS, g.quantile(.9).loc[NS], color=INK2, marker=".", ls="--", lw=1, label="90th percentile")
    for N, v in zip(NS, g.mean().loc[NS]):
        ax.text(N, v + 0.6, f"${v:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_ylabel("oracle minus TWAP proceeds per order ($)")
    ax.set_title("Oracle advantage per order, all days")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="x", visible=False)
    for ax in axs:
        ax.set_xlabel("parent quantity N (shares)")
        ax.set_xticks(NS, NS)
    fig.suptitle("TWAP vs perfect-foresight oracle (non-causal benchmark): rho = 0, T = 10 s, dt = 1 s, "
                 "993 identical windows per N over 3 development days, all fully completed", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PLOTS / "8_twap_vs_oracle_vs_N.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------- main
def main():
    if "--plots-only" in sys.argv:                       # rebuild plots from saved results
        p = pd.read_csv(RES / "paired_windows.csv.gz")
        kids = pd.read_parquet(RES / "child_decisions.parquet")
        plots(pd.read_csv(RES / "summary_by_day_N.csv"), p, kids)
        example_plots(p, kids)
        twap_vs_oracle_plot(p)
        return
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    traj, kids, starts = [], [], []
    for d in DAYS:
        a, b, s = run_day(d)
        traj += a
        kids += b
        starts.append(s)
        print(f"{d}: {s['n_valid']} windows, {time.perf_counter() - t0:.0f}s", flush=True)
    traj, kids = pd.DataFrame(traj), pd.DataFrame(kids)
    p = paired(traj)

    o = traj[traj.strategy == "oracle"]
    checks = {
        "max_abs_realised_minus_planned_usd": float((o.total_proceeds - o.planned_proceeds).abs().max()),
        "oracle_children_with_unfilled_shares": int(((kids.strategy == "oracle") & (kids.unfilled_quantity > 1e-9)).sum()),
        "oracle_non_integer_children": int((kids[kids.strategy == "oracle"].requested_quantity % 1 != 0).sum()),
        "oracle_below_twap_when_both_complete": int((p[p.both_complete].extra_usd < -1e-9).sum()),
        "min_extra_usd_both_complete": float(p[p.both_complete].extra_usd.min()),
        "oracle_fewer_shares_than_twap": int((p.oracle_total_filled < p.twap_total_filled).sum()),
        "identical_decision_times": bool(
            (kids[kids.strategy == "twap"].decision_time.to_numpy() == kids[kids.strategy == "oracle"].decision_time.to_numpy()).all()),
    }
    S = summarise(p, kids)
    incomplete = p[~p.both_complete]
    traj.to_csv(RES / "trajectories.csv.gz", index=False, compression="gzip")
    kids.to_parquet(RES / "child_decisions.parquet", compression="zstd", index=False)
    p.to_csv(RES / "paired_windows.csv.gz", index=False, compression="gzip")
    S.to_csv(RES / "summary_by_day_N.csv", index=False)
    incomplete.to_csv(RES / "incomplete_windows.csv", index=False)
    plots(S, p, kids)
    ex = example_plots(p, kids)
    twap_vs_oracle_plot(p)
    meta = {"days": DAYS, "N": NS, "T": HORIZON, "dt": DT, "rho": RHO, "starts": starts, "checks": checks,
            "examples": ex, "runtime_s": time.perf_counter() - t0, "n_trajectories": len(traj)}
    pd.Series(meta, dtype=object).to_json(RES / "run_meta.json", indent=1)
    print(checks)
    cols = ["day", "N", "n_both_complete", "n_twap_incomplete", "n_oracle_incomplete", "extra_usd_mean", "extra_bps_mean",
            "extra_bps_ci95_low", "extra_bps_ci95_high", "twap_is_parent_bps", "oracle_is_parent_bps",
            "oracle_active_children_mean", "oracle_child_qty_p50", "oracle_child_qty_p90", "pct_oracle_strictly_better"]
    print(S[cols].round(3).to_string())


if __name__ == "__main__":
    main()
