"""Classical baselines vs TWAP and the selected joint-forecasting strategy on the validation and both test days.

    python experiments/baselines/run_baselines.py [--jobs 4]      # simulate the new baselines, then analyse
    python experiments/baselines/run_baselines.py --analyse-only   # tables + figure from saved results

Same windows, N grid, T = 10 s, dt = 1 s, rho = 0 as the earlier experiments. Parameters are fixed (config.json) and
never tuned. Forecast-driven results (oracle, MPC / TWAP rollout, joint ridge, persistence controls) are REUSED from
experiments/exec_forecast; the saved TWAP is re-simulated here as a consistency check.

Incomplete orders: improvements are measured with the parent implementation shortfall (unsold shares are valued at the
terminal mid), expressed in bps and, for dollars, as extra_bps * N * arrival_mid / 1e4 (identical to the raw proceeds
difference whenever both orders complete). Completion is reported separately.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE):
    sys.path.insert(0, str(p))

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
import baseline_strategies as B  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
RES = HERE / "results"
DAYS = [CFG["days"]["validation"]] + CFG["days"]["test"]
DAY_LABEL = {DAYS[0]: f"Validation: {DAYS[0]}", DAYS[1]: f"Test: {DAYS[1]}", DAYS[2]: f"Test: {DAYS[2]}"}
NS = CFG["N"]
NEW = ["twap", "immediate", "exp_front", "exp_back", "u_shape", "depth_adaptive"]
BASELINES = ["immediate", "exp_front", "exp_back", "u_shape", "depth_adaptive"]
CONTROLS = ["rollout+persistence", "mpc+persistence"]
NICE = {"twap": "TWAP", "immediate": "Immediate execution", "exp_front": "Exp. front-loaded (alpha=0.25)",
        "exp_back": "Exp. back-loaded (alpha=0.25)", "u_shape": "U-shaped (kappa=0.5/s)",
        "depth_adaptive": "Depth-adaptive TWAP", "oracle": "Oracle (non-causal)",
        "rollout+persistence": "TWAP rollout + persistence (control)", "mpc+persistence": "MPC + persistence (control)"}
STYLE = {"immediate": dict(color="#7a7a7a", marker="v", ls="-"), "exp_front": dict(color="#257de0", marker="o", ls="-"),
         "exp_back": dict(color="#f47230", marker="s", ls="-"), "u_shape": dict(color="#8e44ad", marker="^", ls="-"),
         "depth_adaptive": dict(color="#d6336c", marker="D", ls="-")}
SEL_COLOR = "#00897b"
ORACLE_C = "#f2a600"
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
_G = {}


# ------------------------------------------------------------------------------------------------- simulate
def make(name):
    return make_strategy({"name": name}) if name in ("twap", "immediate") else B.make_baseline(name, CFG["dt"])


def work(starts):
    ob, times = _G["ob"], _G["times"]
    traj, kids = [], []
    for s in starts:
        for N in NS:
            for name in NEW:
                summ, ch, _, _ = run_trajectory(ob, times, s, N, CFG["T"], CFG["dt"], CFG["rho"], make(name), f"{name}|{N}|{s}")
                traj.append({"strategy": name, "N": N, "starting_time": s, **{k: summ[k] for k in (
                    "total_proceeds", "total_filled", "total_unfilled", "completion_rate", "fully_completed",
                    "is_parent_bps", "arrival_mid", "terminal_mid", "shares_beyond_best_bid")}})
                kids += [{"strategy": name, "N": N, "starting_time": s, "decision_index": c["decision_index"],
                          "requested_quantity": c["requested_quantity"], "filled_quantity": c["filled_quantity"],
                          "remaining_inventory_before": c["remaining_inventory_before"], "proceeds": c["proceeds"]}
                         for c in ch]
    return traj, kids


def simulate(day, jobs):
    d = T.load_day(day)
    ob, times = d.orderbook.to_numpy(np.int64), d.times
    del d
    valid, _ = validate_starts(times, starting_times(CFG["start_first"], CFG["start_last"], CFG["start_every"]), [CFG["T"]])
    _G.update(ob=ob, times=times)
    chunks = [valid[i::jobs * 3] for i in range(jobs * 3) if valid[i::jobs * 3]]
    traj, kids = [], []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as ex:
        for a, b in ex.map(work, chunks):
            traj += a
            kids += b
    t, k = pd.DataFrame(traj), pd.DataFrame(kids)
    t["day"], k["day"] = day, day
    return t, k


# --------------------------------------------------------------------------------------------------- analysis
def saved(day):
    d = ROOT / CFG["saved_forecast_results"][day]
    return (pd.read_csv(d / "trajectories.csv.gz"), pd.read_parquet(d / "child_decisions.parquet"))


def ci(x):
    b = CFG["bootstrap"]
    return block_bootstrap_mean(np.asarray(x, float), b["block_length"], b["n_boot"], b["seed"])


def table_of(traj):
    """strategy x (N, window) wide tables."""
    key = ["day", "N", "starting_time"]
    ISb = traj.pivot(index=key, columns="strategy", values="is_parent_bps")
    comp = traj.pivot(index=key, columns="strategy", values="completion_rate")
    full = traj.pivot(index=key, columns="strategy", values="fully_completed").astype(bool)
    unf = traj.pivot(index=key, columns="strategy", values="total_unfilled")
    arr = traj[traj.strategy == "twap"].set_index(key).arrival_mid
    return ISb.sort_index(), comp.sort_index(), full.sort_index(), unf.sort_index(), arr.sort_index()


def improvement(ISb, arr, a, b):
    """(extra bps, extra $) of strategy a over strategy b per window, from parent IS (valid for incomplete orders)."""
    bps = ISb[b] - ISb[a]
    usd = bps * ISb.index.get_level_values("N").to_numpy() * arr.reindex(ISb.index).to_numpy() / 1e4
    return bps, usd


def select_strategy(ISb, arr):
    cands = CFG["selection"]["candidates"]
    val = ISb.xs(DAYS[0], level="day", drop_level=False)
    score = {c: float(improvement(val, arr, c, "twap")[0].mean()) for c in cands}
    return max(score, key=score.get), score


def metrics(ISb, comp, full, unf, arr, strategies):
    rows = []
    Nlev = ISb.index.get_level_values("N")
    dlev = ISb.index.get_level_values("day")
    for sid in strategies:
        bps, usd = improvement(ISb, arr, sid, "twap")
        for day in DAYS:
            for N in NS + ["all"]:
                m = (dlev == day) & ((Nlev == N) if N != "all" else True)
                x, u = bps[m].to_numpy(), usd[m].to_numpy()
                lo, hi = ci(x)
                _, ulo_hi = None, ci(u)
                rows.append(dict(strategy=sid, day=day, N=N, n_windows=int(m.sum()), extra_usd_mean=u.mean(),
                                 extra_usd_median=np.median(u), extra_usd_ci95_low=ulo_hi[0], extra_usd_ci95_high=ulo_hi[1],
                                 extra_bps_mean=x.mean(), extra_bps_median=np.median(x), extra_bps_ci95_low=lo,
                                 extra_bps_ci95_high=hi, completion_rate=comp.loc[m, sid].mean(),
                                 pct_fully_completed=100 * full.loc[m, sid].mean(), unfilled_mean=unf.loc[m, sid].mean(),
                                 pct_beats_twap=100 * (x > 1e-9).mean(), pct_equal_twap=100 * (np.abs(x) <= 1e-9).mean(),
                                 pct_worse_than_twap=100 * (x < -1e-9).mean()))
    return pd.DataFrame(rows)


def paired_vs_baselines(ISb, comp, arr, sel, strategies):
    rows = []
    Nlev, dlev = ISb.index.get_level_values("N"), ISb.index.get_level_values("day")
    for b in strategies:
        bps, usd = improvement(ISb, arr, sel, b)
        for day in DAYS:
            for N in NS + ["all"]:
                m = (dlev == day) & ((Nlev == N) if N != "all" else True)
                x, u = bps[m].to_numpy(), usd[m].to_numpy()
                lo, hi = ci(x)
                ulo, uhi = ci(u)
                rows.append(dict(selected=sel, baseline=b, day=day, N=N, n_windows=int(m.sum()), improvement_usd_mean=u.mean(),
                                 improvement_usd_median=np.median(u), improvement_usd_ci95_low=ulo, improvement_usd_ci95_high=uhi,
                                 improvement_bps_mean=x.mean(), improvement_bps_median=np.median(x), improvement_bps_ci95_low=lo,
                                 improvement_bps_ci95_high=hi, pct_selected_better=100 * (x > 1e-9).mean(),
                                 pct_equal=100 * (np.abs(x) <= 1e-9).mean(), pct_selected_worse=100 * (x < -1e-9).mean(),
                                 baseline_completion=comp.loc[m, b].mean(), selected_completion=comp.loc[m, sel].mean()))
    return pd.DataFrame(rows)


def schedules(kids_all, strategies):
    k = kids_all[kids_all.strategy.isin(strategies)]
    return (k.groupby(["strategy", "day", "N", "decision_index"])
            .agg(mean_requested=("requested_quantity", "mean"), mean_filled=("filled_quantity", "mean"),
                 n_windows=("starting_time", "nunique")).reset_index())


# ------------------------------------------------------------------------------------------------------ figure
def figure(M, sel, out, rho=0.0, oracle_label="Oracle (perfect foresight, non-causal)"):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": .6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.0), sharey=True)
    vals = M[M.N != "all"].extra_usd_mean.to_numpy()
    cand = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]
    top, bot = max(vals.max(), 1), min(vals.min(), -1)
    ticks = sorted({-c for c in cand if c <= abs(bot) * 3.5} | {0} | {c for c in cand if c <= top * 3.5})
    for ax, day in zip(axs, DAYS):
        ax.axhline(0, color=INK, lw=2.0, zorder=2)
        for b in BASELINES:
            d = M[(M.strategy == b) & (M.day == day) & (M.N != "all")].assign(N=lambda x: x.N.astype(int)).sort_values("N")
            ax.plot(d.N, d.extra_usd_mean, lw=1.7, ms=5, zorder=3, **STYLE[b])
        d = M[(M.strategy == "oracle") & (M.day == day) & (M.N != "all")].assign(N=lambda x: x.N.astype(int)).sort_values("N")
        ax.plot(d.N, d.extra_usd_mean, color=ORACLE_C, lw=2.4, ls="--", marker="*", ms=10, zorder=5)
        d = M[(M.strategy == sel) & (M.day == day) & (M.N != "all")].assign(N=lambda x: x.N.astype(int)).sort_values("N")
        ax.fill_between(d.N, d.extra_usd_ci95_low, d.extra_usd_ci95_high, color=SEL_COLOR, alpha=0.22, lw=0, zorder=4)
        ax.plot(d.N, d.extra_usd_mean, color=SEL_COLOR, lw=3.8, marker="o", ms=7, mec="white", mew=1.2, zorder=6)
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.set_xticks(NS)
        ax.tick_params(axis="x", labelrotation=45)
        ax.set_title(DAY_LABEL[day])
        ax.set_xlabel("parent order size N (shares)")
    axs[0].set_ylabel("extra proceeds vs TWAP per order ($, symlog)")
    handles = [plt.Line2D([], [], color=INK, lw=2.0, label="TWAP (zero line)")]
    handles += [plt.Line2D([], [], lw=1.7, ms=6, label=NICE[b], **STYLE[b]) for b in BASELINES]
    handles += [plt.Line2D([], [], color=ORACLE_C, lw=2.4, ls="--", marker="*", ms=10, label=oracle_label)]
    handles += [plt.Line2D([], [], color=SEL_COLOR, lw=3.8, marker="o", ms=7, mec="white",
                           label=f"{sel.replace('rollout', 'TWAP rollout').replace('mpc', 'MPC').replace('+joint_ridge', ' + joint ridge')} "
                                 "(selected; band: 95% block-bootstrap CI)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Classical scheduling baselines vs the selected joint-forecast strategy, relative to TWAP "
                 f"(rho = {rho:g}, T = 10 s, dt = 1 s; exponential and U-shaped schedules are literature-inspired baselines)",
                 fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    if a.analyse_only:
        new_t = pd.read_csv(RES / "baseline_trajectories.csv.gz")
        new_k = pd.read_parquet(RES / "baseline_child_decisions.parquet")
    else:
        t0 = time.time()
        parts = [simulate(d, a.jobs) for d in DAYS]
        new_t, new_k = pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])
        new_t.to_csv(RES / "baseline_trajectories.csv.gz", index=False, compression="gzip")
        new_k.to_parquet(RES / "baseline_child_decisions.parquet", compression="zstd", index=False)
        print(f"simulated in {time.time() - t0:.0f}s")
    # reuse the forecast-driven runs
    reuse = ["oracle", "mpc+joint_ridge", "rollout+joint_ridge"] + CONTROLS
    st, sk = [], []
    for d in DAYS:
        t, k = saved(d)
        t = t[t.strategy.isin(reuse + ["twap"])].assign(day=d)
        k = k[k.strategy.isin(reuse)].assign(day=d)
        st.append(t)
        sk.append(k)
    old_t, old_k = pd.concat(st), pd.concat(sk)
    # consistency: the re-simulated TWAP equals the saved one exactly
    key = ["day", "N", "starting_time"]
    a_ = new_t[new_t.strategy == "twap"].set_index(key).total_proceeds.sort_index()
    b_ = old_t[old_t.strategy == "twap"].set_index(key).total_proceeds.sort_index()
    twap_diff = float((a_ - b_.reindex(a_.index)).abs().max())
    traj = pd.concat([new_t, old_t[old_t.strategy != "twap"][new_t.columns.intersection(old_t.columns)]], ignore_index=True)
    ISb, comp, full, unf, arr = table_of(traj)
    sel, score = select_strategy(ISb, arr)
    allids = ["oracle"] + BASELINES + CONTROLS + [sel] + [c for c in CFG["selection"]["candidates"] if c != sel]
    M = metrics(ISb, comp, full, unf, arr, allids)
    P = paired_vs_baselines(ISb, comp, arr, sel, BASELINES + CONTROLS + ["twap"])
    kids_all = pd.concat([new_k, old_k], ignore_index=True)
    S = schedules(kids_all, ["twap"] + BASELINES + CONTROLS + ["oracle", sel])
    M.to_csv(RES / "metrics_vs_twap.csv", index=False)
    P.to_csv(RES / "selected_vs_baselines_paired.csv", index=False)
    S.to_csv(RES / "average_child_schedules.csv", index=False)
    # verification
    proc = traj.pivot(index=key, columns="strategy", values="total_proceeds").sort_index()
    both = full[sel] & full["twap"]
    chk = dict(selected=sel, validation_scores_bps=score, resimulated_twap_equals_saved_max_abs_usd=twap_diff,
               n_windows_per_day_N={d: int(len(ISb.xs(d, level="day")) / len(NS)) for d in DAYS},
               inventory_conservation_max_abs=float((new_t.total_filled + new_t.total_unfilled - new_t.N).abs().max()),
               proceeds_accounting_max_abs=float((new_k.groupby(["strategy", "day", "N", "starting_time"]).proceeds.sum().sort_index().to_numpy()
                                                  - new_t.set_index(["strategy", "day", "N", "starting_time"]).sort_index().total_proceeds.to_numpy()).__abs__().max()),
               parent_is_dollars_equal_proceeds_difference_when_both_complete_max_abs=float(np.abs(
                   improvement(ISb, arr, sel, "twap")[1][both].to_numpy() - (proc[sel] - proc["twap"])[both].to_numpy()).max()),
               incomplete_trajectories={s: int((~full[s]).sum()) for s in allids + ["twap"]},
               final_decision_requests_all_remaining_violations={
                   s: int((lambda k: (k.requested_quantity != k.remaining_inventory_before).sum())(
                       new_k[(new_k.strategy == s) & (new_k.decision_index == new_k.decision_index.max())]))
                   for s in BASELINES})
    (RES / "run_meta.json").write_text(json.dumps({"config": CFG, "checks": chk}, indent=1, default=float))
    figure(M, sel, RES / "baselines_comparison")
    print(json.dumps(chk, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(M[M.N == "all"][["strategy", "day", "extra_usd_mean", "extra_bps_mean", "pct_beats_twap", "completion_rate"]].round(3).to_string(index=False))
    print(P[P.N == "all"][["baseline", "day", "improvement_usd_mean", "improvement_bps_mean", "improvement_bps_ci95_low", "improvement_bps_ci95_high", "pct_selected_better"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
