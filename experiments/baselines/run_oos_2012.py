"""Out-of-period generalisation: the baselines comparison on the original LOBSTER AAPL sample day 2012-06-21.

    python experiments/baselines/run_oos_2012.py [--jobs 4]

Nothing is retrained or tuned: the forecasters are the models trained on the first two 2019 development days, the
baseline parameters are the fixed ones, and the selected strategy (MPC + joint ridge) was chosen on the 2019-07-30
validation day (at every rho). Same N grid, T = 10 s, dt = 1 s, windows 10:00-15:30 every 60 s, for rho = 0 ... 1.
The 2012 book is very different from the 2019-2020 books (price ~$580, spreads ~15 ticks, visible depth ~1,300 shares),
so orders can exceed the visible depth: improvements use parent implementation shortfall and completion is reported.
Also reported: how well each forecaster's dollar-proceeds predictions transfer to this period.
"""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE, HERE.parent / "exec_forecast", HERE.parent / "oracle"):
    sys.path.insert(0, str(p))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay.data import load_lobster  # noqa: E402
from lobster_replay.runner import validate_starts  # noqa: E402
from lobster_replay.simulation import latest_snapshot_index, starting_times  # noqa: E402
import exec_forecasters as XF  # noqa: E402
import run_baselines as RB  # noqa: E402
import run_rho_sweep as RS  # noqa: E402

DAY = "2012-06-21"
RHOS = [0.0, 0.3, 0.5, 0.7, 1.0]
SEL = "mpc+joint_ridge"                      # selected on 2019-07-30 (all rho); frozen
OUT = HERE / "results_oos_2012"
PATH = ROOT / "data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_{}_10.csv"


def load():
    d = load_lobster(str(PATH).format("message"), str(PATH).format("orderbook"))
    return d.orderbook.to_numpy(np.int64), d.times


def simulate(ob, times, rho, jobs):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    valid, excl = validate_starts(times, starting_times(36000.0, 55800.0, 60.0), [10])
    RS._G.update(ob=ob, times=times)
    chunks = [(valid[i::jobs * 3], rho) for i in range(jobs * 3) if valid[i::jobs * 3]]
    traj, kids = [], []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as ex:
        for a, b, _ in ex.map(RS.work, chunks):
            traj += a
            kids += b
    return pd.DataFrame(traj).assign(day=DAY, rho=rho), pd.DataFrame(kids).assign(day=DAY, rho=rho), len(valid)


def analyse(rho, traj, kids):
    RB.DAYS = [DAY]
    ISb, comp, full, unf, arr = RB.table_of(traj)
    ctr = ["rollout+persistence", "mpc+persistence"]
    allids = ["oracle"] + RB.BASELINES + ctr + [SEL, "rollout+joint_ridge"]
    M = RB.metrics(ISb, comp, full, unf, arr, allids)
    P = RB.paired_vs_baselines(ISb, comp, arr, SEL, RB.BASELINES + ctr + ["twap"])
    S = RB.schedules(kids, ["twap"] + RB.BASELINES + ctr + ["oracle", SEL])
    # raw-proceeds comparison only where both orders complete (reported separately from the parent-IS measure)
    return M.assign(rho=rho), P.assign(rho=rho), S.assign(rho=rho), full


def forecast_quality(ob, times, n_times=900, seed=0):
    """Dollar-proceeds forecast errors of the three forecasters on this period (same models, no refit)."""
    rng = np.random.default_rng(seed)
    valid, _ = validate_starts(times, starting_times(36000.0, 55800.0, 60.0), [10])
    all_t = np.array([s + k for s in valid for k in range(10)])
    ts = np.sort(rng.choice(all_t, size=min(n_times, len(all_t)), replace=False))
    prov = XF.CausalHistory(ob, times)
    fcs = XF.make_forecasters(prov, ["persistence", "joint_ridge", "liquidity_ridge"])
    hs, qs = np.array([1, 5, 10]), np.array([300.0, 600.0, 1000.0])
    rows = []
    for t in ts:
        j0 = latest_snapshot_index(times, t)
        bp, bs = ob[j0, 2::4] / 1e4, ob[j0, 3::4].astype(float)
        class O:  # minimal observation: the book at t
            pass
        o = O(); o.time = float(t); o.bid_prices, o.bid_sizes = bp, bs
        real = []
        for h in hs:
            jh = latest_snapshot_index(times, t + h)
            R, ok = XF.book_proceeds(ob[jh, 2::4] / 1e4, ob[jh, 3::4].astype(float), qs)
            real.append(R)
        real = np.array(real)
        for name, f in fcs.items():
            pred = f.matrix(o, hs, qs)
            for a, h in enumerate(hs):
                for b, q in enumerate(qs):
                    rows.append((name, int(h), int(q), pred[a, b], real[a, b], bp[0] * q))
    df = pd.DataFrame(rows, columns=["forecaster", "h", "q", "pred", "real", "notional"])
    df["fillable_real"] = df.real.notna()
    df["err_bps"] = 1e4 * (df.pred - df.real) / df.notional
    g = df[df.real.notna()].groupby(["forecaster", "h", "q"])
    out = g.agg(n=("err_bps", "size"), mean_err_bps=("err_bps", "mean"), mae_bps=("err_bps", lambda x: x.abs().mean()),
                nan_pred_pct=("pred", lambda x: 100 * x.isna().mean())).reset_index()
    out["real_unfillable_pct"] = out.apply(lambda r: 100 * (~df[(df.h == r.h) & (df.q == r.q) & (df.forecaster == r.forecaster)].fillable_real).mean(), axis=1)
    return out


def figure(M, out):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": RB.INK2, "xtick.color": RB.INK2,
                         "ytick.color": RB.INK2, "axes.grid": True, "grid.color": RB.GRIDC, "grid.linewidth": .6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 9), sharex=True, sharey=True)
    Mn = M[M.N != "all"].assign(N=lambda d: d.N.astype(int))
    cand = [1, 3, 10, 30, 100, 300, 1000, 3000]
    v = Mn.extra_usd_mean
    ticks = sorted({-c for c in cand if c <= abs(min(v.min(), -1)) * 3.5} | {0} | {c for c in cand if c <= max(v.max(), 1) * 3.5})
    for ax, rho in zip(axs.ravel(), RHOS):
        g = Mn[Mn.rho == rho]
        ax.axhline(0, color=RB.INK, lw=2, zorder=2)
        for b in RB.BASELINES:
            d = g[g.strategy == b].sort_values("N")
            ax.plot(d.N, d.extra_usd_mean, lw=1.6, ms=4.5, zorder=3, **RB.STYLE[b])
        d = g[g.strategy == "oracle"].sort_values("N")
        ax.plot(d.N, d.extra_usd_mean, color=RB.ORACLE_C, lw=2.2, ls="--", marker="*", ms=8, zorder=5)
        d = g[g.strategy == SEL].sort_values("N")
        ax.fill_between(d.N, d.extra_usd_ci95_low, d.extra_usd_ci95_high, color=RB.SEL_COLOR, alpha=.22, lw=0, zorder=4)
        ax.plot(d.N, d.extra_usd_mean, color=RB.SEL_COLOR, lw=3.4, marker="o", ms=6, mec="white", mew=1, zorder=6)
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.set_xticks(RB.NS); ax.tick_params(axis="x", labelrotation=45)
        ax.set_title(f"rho = {rho:g}")
        ax.set_xlabel("parent order size N (shares)")
    fig.supylabel("extra proceeds vs TWAP per order ($, symlog; parent-IS based)", fontsize=10)
    axs[1, 2].axis("off")
    h = [plt.Line2D([], [], color=RB.INK, lw=2, label="TWAP (zero line)")]
    h += [plt.Line2D([], [], lw=1.6, ms=5, label=RB.NICE[b], **RB.STYLE[b]) for b in RB.BASELINES]
    h += [plt.Line2D([], [], color=RB.ORACLE_C, lw=2.2, ls="--", marker="*", ms=9,
                     label="Oracle schedule (rho=0-optimal; not optimal for rho>0)"),
          plt.Line2D([], [], color=RB.SEL_COLOR, lw=3.4, marker="o", ms=6, mec="white",
                     label="MPC + joint ridge (selected on 2019-07-30;\nband: 95% block-bootstrap CI)")]
    axs[1, 2].legend(handles=h, loc="center", fontsize=9)
    fig.suptitle(f"Out-of-period generalisation: LOBSTER AAPL {DAY} (models trained on 2019 data, nothing refit; T = 10 s, dt = 1 s)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    ob, times = load()
    Ms, Ps, Ss, checks = [], [], [], {}
    for rho in RHOS:
        t0 = time.time()
        f_t, f_k = OUT / f"trajectories_rho{rho:g}.csv.gz", OUT / f"child_decisions_rho{rho:g}.parquet"
        if a.analyse_only and f_t.exists():
            traj, kids, nv = pd.read_csv(f_t), pd.read_parquet(f_k), None
        else:
            traj, kids, nv = simulate(ob, times, rho, a.jobs)
            traj.to_csv(f_t, index=False, compression="gzip")
            kids.to_parquet(f_k, compression="zstd", index=False)
        M, P, S, full = analyse(rho, traj, kids)
        Ms.append(M); Ps.append(P); Ss.append(S)
        checks[f"{rho:g}"] = dict(
            n_windows=nv, inventory_conservation_max_abs=float((traj.total_filled + traj.total_unfilled - traj.N).abs().max()),
            proceeds_accounting_max_abs=float((kids.groupby(["strategy", "N", "starting_time"]).proceeds.sum().sort_index().to_numpy()
                                               - traj.set_index(["strategy", "N", "starting_time"]).sort_index().total_proceeds.to_numpy()).__abs__().max()),
            incomplete_trajectories={s: int((~full[s]).sum()) for s in full.columns},
            final_decision_requests_all_remaining_violations={
                s: int((lambda k: (k.requested_quantity != k.remaining_inventory_before).sum())(
                    kids[(kids.strategy == s) & (kids.decision_index == kids.decision_index.max())]))
                for s in RB.BASELINES + ["oracle"] + list(RS.POL)})
        print(f"rho={rho:g} done in {time.time() - t0:.0f}s", flush=True)
    M, P, S = pd.concat(Ms), pd.concat(Ps), pd.concat(Ss)
    M.to_csv(OUT / "metrics_vs_twap.csv", index=False)
    P.to_csv(OUT / "selected_vs_baselines_paired.csv", index=False)
    S.to_csv(OUT / "average_child_schedules.csv", index=False)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
    figure(M, OUT / "oos_2012_comparison_all_rho")
    fq = forecast_quality(ob, times)
    fq.to_csv(OUT / "forecast_quality.csv", index=False)
    pd.set_option("display.width", 250)
    print(M[(M.N == "all")].pivot(index="strategy", columns="rho", values="extra_usd_mean").round(2).to_string())
    print(M[(M.N == "all")].pivot(index="strategy", columns="rho", values="completion_rate").round(4).to_string())
    print(fq.groupby("forecaster")[["mae_bps", "mean_err_bps", "nan_pred_pct", "real_unfillable_pct"]].mean().round(3))


if __name__ == "__main__":
    main()
