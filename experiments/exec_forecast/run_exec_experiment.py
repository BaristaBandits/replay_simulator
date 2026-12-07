"""Forecast-driven execution (greedy, TWAP rollout, MPC) x (persistence, joint ridge, liquidity ridge) vs TWAP and
the perfect-foresight oracle (NON-CAUSAL reference), on the validation day 2019-07-30 only, rho = 0.

    python experiments/exec_forecast/run_exec_experiment.py [--jobs 4]
    python experiments/exec_forecast/run_exec_experiment.py --analyse-only      # tables + plots from saved results
    python experiments/exec_forecast/run_exec_experiment.py --smoke              # a few windows

All strategies run through the unchanged replay simulator (lobster_replay.runner.run_trajectory) on identical
starting windows and decision timestamps. Learned forecasters are the models trained on the first two development
days only. The held-out test days are never loaded.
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
for p in (ROOT, HERE.parent / "oracle", HERE):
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
from oracle import ORACLE_LABEL, OracleSchedule, decision_books, oracle_schedule  # noqa: E402

import exec_forecasters as XF  # noqa: E402
import exec_policies as XP  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
RES, PLOTS = HERE / "results", HERE / "plots"
ALGOS, FCS = CFG["algorithms"], CFG["forecasters"]
POLICY_IDS = [f"{a}+{f}" for a in ALGOS for f in FCS]
ALL_IDS = ["twap", "oracle"] + POLICY_IDS
ALGO_NAME = {"greedy": "Greedy", "rollout": "TWAP rollout", "mpc": "MPC"}
FC_NAME = {"persistence": "persistence", "joint_ridge": "joint ridge", "liquidity_ridge": "liquidity ridge"}
TIE = 1e-9
KEEP_CHILD = ["decision_index", "decision_time", "requested_quantity", "filled_quantity", "unfilled_quantity",
              "remaining_inventory_before", "best_bid_price", "best_bid_size", "top10_bid_depth", "proceeds",
              "shares_beyond_best_bid"]
KEEP_TRAJ = ["total_proceeds", "total_filled", "total_unfilled", "completion_rate", "fully_completed",
             "is_parent_bps", "is_exec_bps", "arrival_mid", "terminal_mid", "shares_beyond_best_bid",
             "avg_levels_touched", "n_children_traded"]

INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
ALGO_C = {"greedy": "#257de0", "rollout": "#f47230", "mpc": "#00b894"}
FC_STYLE = {"persistence": ("-", "o"), "joint_ridge": ("--", "s"), "liquidity_ridge": (":", "^")}
ORACLE_C = "#f2a600"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRIDC, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.8, "legend.frameon": False})


def label(sid):
    if sid == "twap":
        return "TWAP"
    if sid == "oracle":
        return "Oracle (non-causal)"
    a, f = sid.split("+")
    return f"{ALGO_NAME[a]} + {FC_NAME[f]}"


def style(sid):
    if sid == "twap":
        return dict(color=INK, ls="-", marker="D", ms=3.5, lw=2.2)
    if sid == "oracle":
        return dict(color=ORACLE_C, ls="-", marker="*", ms=7, lw=2.2)
    a, f = sid.split("+")
    ls, mk = FC_STYLE[f]
    return dict(color=ALGO_C[a], ls=ls, marker=mk, ms=4)


# ---------------------------------------------------------------------------------------------------- run
_G = {}


def work(chunk):
    ob, times = _G["ob"], _G["times"]
    T_, dt, rho = CFG["T"], CFG["dt"], CFG["rho"]
    prov = XF.CausalHistory(ob, times)
    fcs = XF.make_forecasters(prov, FCS)
    traj, kids, logs, leaks = [], [], [], 0
    for s in chunk:
        books = decision_books(ob, times, s, T_, dt)
        for N in CFG["N"]:
            sched, planned, _ = oracle_schedule(books, N)
            specs = [("twap", make_strategy({"name": "twap"})), ("oracle", OracleSchedule(sched))]
            specs += [(f"{a}+{f}", XP.POLICIES[a](fcs[f], grid=CFG["action_grid"])) for a in ALGOS for f in FCS]
            for sid, strat in specs:
                prov.max_time_read = -np.inf
                summ, ch, _, _ = run_trajectory(ob, times, s, N, T_, dt, rho, strat, f"{sid}|{N}|{s:.0f}")
                if prov.max_time_read > s + T_ - dt:        # a snapshot after the last decision time was read
                    leaks += 1
                row = {"strategy": sid, "N": N, "starting_time": s, **{k: summ[k] for k in KEEP_TRAJ}}
                if sid == "oracle":
                    row["planned_proceeds"] = planned / 1e4
                traj.append(row)
                kids += [{"strategy": sid, "N": N, "starting_time": s, **{k: c[k] for k in KEEP_CHILD}} for c in ch]
                for rec in getattr(strat, "log", []):
                    logs.append({"strategy": sid, "N": N, "starting_time": s, **rec})
    stats = {f: {"compute_seconds": fc.compute_seconds, "n_computed": getattr(fc, "n_computed", 0)}
             for f, fc in fcs.items()}
    return traj, kids, logs, leaks, stats


def run_all(jobs, smoke):
    d = T.load_day(CFG["day"])
    ob, times = d.orderbook.to_numpy(np.int64), d.times
    del d
    valid, excluded = validate_starts(times, starting_times(CFG["start_first"], CFG["start_last"], CFG["start_every"]),
                                      [CFG["T"]])
    if smoke:
        valid = valid[::max(1, len(valid) // 12)]
        CFG["N"] = [800, 1500]
    _G.update(ob=ob, times=times)
    n_chunks = max(1, jobs * 3)
    chunks = [valid[i::n_chunks] for i in range(n_chunks) if valid[i::n_chunks]]
    t0 = time.perf_counter()
    traj, kids, logs, leaks, stats = [], [], [], 0, {}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
        for k, (a, b, c, lk, st) in enumerate(ex.map(work, chunks)):
            traj += a; kids += b; logs += c; leaks += lk
            for f, v in st.items():
                s_ = stats.setdefault(f, {"compute_seconds": 0.0, "n_computed": 0})
                s_["compute_seconds"] += v["compute_seconds"]
                s_["n_computed"] += v["n_computed"]
            print(f"chunk {k + 1}/{len(chunks)} done, {time.perf_counter() - t0:.0f}s", flush=True)
    meta = {"n_valid_windows": len(valid), "excluded": excluded, "runtime_s": time.perf_counter() - t0,
            "history_future_reads": leaks, "forecast_compute": stats, "smoke": smoke, "N": CFG["N"]}
    return pd.DataFrame(traj), pd.DataFrame(kids), pd.DataFrame(logs), meta


# ------------------------------------------------------------------------------------------------ analysis
def ci(x, lo_hi=True):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    b = CFG["bootstrap"]
    return block_bootstrap_mean(x, b["block_length"], b["n_boot"], b["seed"])


def wide(traj, col):
    return traj.pivot(index=["N", "starting_time"], columns="strategy", values=col).sort_index()


def paired_table(P, C, arr, base, ids, kind):
    """Strategy minus `base` (a column name, or {sid: base column}) on windows where both complete."""
    rows = []
    for sid in ids:
        b = base[sid] if isinstance(base, dict) else base
        if b is None:
            continue
        ok = (C[sid] & C[b]).to_numpy()
        diff = (P[sid] - P[b]).to_numpy()
        N = P.index.get_level_values("N").to_numpy()
        notional = N * arr.reindex(P.index).to_numpy()
        for Nv in sorted(set(N)) + ["all"]:
            m = ok & (N == Nv if Nv != "all" else True)
            d = diff[m]
            bps = 1e4 * d / notional[m]
            lo, hi = ci(bps)
            rows.append({"comparison": kind, "strategy": sid, "baseline": b, "N": Nv, "n_windows": int(m.sum()),
                         "n_incomplete_excluded": int((~ok & (N == Nv if Nv != "all" else True)).sum()),
                         "extra_usd_mean": d.mean(), "extra_usd_median": np.median(d), "extra_bps_mean": bps.mean(),
                         "extra_bps_median": np.median(bps), "extra_bps_ci95_low": lo, "extra_bps_ci95_high": hi,
                         "pct_better": 100 * (d > TIE).mean(), "pct_equal": 100 * (np.abs(d) <= TIE).mean(),
                         "pct_worse": 100 * (d < -TIE).mean(), "extra_usd_sum": d.sum()})
    return pd.DataFrame(rows)


def analyse(traj, kids, logs, meta):
    P, C = wide(traj, "total_proceeds"), wide(traj, "fully_completed").astype(bool)
    arr = traj[traj.strategy == "twap"].set_index(["N", "starting_time"]).arrival_mid.sort_index()
    out = {}
    # per strategy and N
    g = traj.groupby(["strategy", "N"])
    S = g.agg(n_windows=("total_proceeds", "size"), proceeds_mean=("total_proceeds", "mean"),
              proceeds_median=("total_proceeds", "median"), is_parent_bps_mean=("is_parent_bps", "mean"),
              is_parent_bps_median=("is_parent_bps", "median"), completion_rate=("completion_rate", "mean"),
              full_completion_pct=("fully_completed", lambda x: 100 * x.mean()), unfilled_mean=("total_unfilled", "mean"),
              unfilled_max=("total_unfilled", "max"), beyond=("shares_beyond_best_bid", "sum"),
              filled=("total_filled", "sum"), levels=("avg_levels_touched", "mean")).reset_index()
    S["frac_beyond_best_bid"] = S.pop("beyond") / S.pop("filled")
    out["summary_by_strategy_N"] = S
    ids = [s for s in ALL_IDS if s != "twap"]
    pt = paired_table(P, C, arr, "twap", ids, "vs_twap")
    out["paired_vs_twap"] = pt
    base = {s: f"{s.split('+')[0]}+persistence" for s in POLICY_IDS if not s.endswith("persistence")}
    out["paired_vs_persistence"] = paired_table(P, C, arr, base, list(base), "vs_same_algorithm_persistence")
    # oracle capture: ratio of aggregate paired improvements, not an average of ratios
    N = P.index.get_level_values("N").to_numpy()
    rows = []
    for sid in POLICY_IDS:
        ok = (C[sid] & C["twap"] & C["oracle"]).to_numpy()
        for Nv in sorted(set(N)) + ["all"]:
            m = ok & (N == Nv if Nv != "all" else True)
            gain = (P[sid] - P["twap"]).to_numpy()[m].sum()
            room = (P["oracle"] - P["twap"]).to_numpy()[m].sum()
            rows.append({"strategy": sid, "N": Nv, "n_windows": int(m.sum()), "sum_extra_usd": gain,
                         "sum_oracle_extra_usd": room, "oracle_capture_pct": 100 * gain / room})
    out["oracle_capture"] = pd.DataFrame(rows)
    # child order quantities per decision instant, cumulative fraction sold
    k2 = kids.copy()
    out["child_quantity_by_instant"] = (k2.groupby(["strategy", "N", "decision_index"])
                                        .agg(mean_requested=("requested_quantity", "mean"),
                                             mean_filled=("filled_quantity", "mean"),
                                             share_zero=("requested_quantity", lambda x: (x == 0).mean()),
                                             mean_best_bid_size=("best_bid_size", "mean"),
                                             mean_depth10=("top10_bid_depth", "mean")).reset_index())
    k2 = k2.sort_values(["strategy", "N", "starting_time", "decision_index"])
    k2["cum_frac"] = k2.groupby(["strategy", "N", "starting_time"]).filled_quantity.cumsum() / k2["N"]
    out["cumulative_fraction_sold"] = k2.groupby(["strategy", "N", "decision_index"]).cum_frac.mean().reset_index()
    # latency and fallbacks (policies only)
    if len(logs):
        L = logs[logs.optimised.astype(bool)].copy()
        L["t_opt_s"] = L.t_decision_s - L.t_forecast_s
        grp = L.groupby("strategy")
        lat = grp.agg(optimised_decisions=("q", "size"), decision_ms=("t_decision_s", lambda x: 1e3 * x.mean()),
                      forecast_interp_ms=("t_forecast_s", lambda x: 1e3 * x.mean()),
                      optimisation_ms=("t_opt_s", lambda x: 1e3 * x.mean()),
                      optimisation_ms_p95=("t_opt_s", lambda x: 1e3 * x.quantile(.95)),
                      pct_decisions_deviating_from_twap=("q", lambda x: np.nan),
                      mean_tied_optima=("n_tied", "mean"),
                      pct_decisions_no_feasible_fallback=("fallback_no_feasible", lambda x: 100 * x.mean()),
                      pct_decisions_with_excluded_candidates=("n_excluded", lambda x: 100 * (x > 0).mean()),
                      forecast_cells=("cells", "sum"), depth_nan_cells=("depth_nan", "sum"),
                      interp_fallback_cells=("interp_fallback", "sum")).reset_index()
        lat["pct_decisions_deviating_from_twap"] = lat.strategy.map(
            L.assign(dev=(L.q != L.twap_q)).groupby("strategy").dev.mean() * 100)
        lat["pct_cells_unavailable_insufficient_depth"] = 100 * lat.depth_nan_cells / lat.forecast_cells.clip(lower=1)
        lat["pct_cells_interpolation_fallback"] = 100 * lat.interp_fallback_cells / lat.forecast_cells.clip(lower=1)
        fc = {f: v["compute_seconds"] / max(v["n_computed"], 1) * 1e3 for f, v in meta["forecast_compute"].items()
              if v["n_computed"]}
        lat["forecast_compute_ms_per_decision_time_uncached"] = lat.strategy.str.split("+").str[1].map(fc)
        out["latency_and_fallbacks"] = lat
        out["_L"] = L
    return out


def verification(traj, kids, meta):
    P, C = wide(traj, "total_proceeds"), wide(traj, "fully_completed").astype(bool)
    chk = {"n_windows": meta["n_valid_windows"], "n_trajectories": len(traj),
           "history_reads_after_last_decision": meta["history_future_reads"],
           "inventory_conservation_max_abs_error": float(
               (traj.total_filled + traj.total_unfilled - traj.N).abs().max()),
           "proceeds_accounting_max_abs_error": float(
               (kids.groupby(["strategy", "N", "starting_time"]).proceeds.sum().sort_index().to_numpy()
                - traj.set_index(["strategy", "N", "starting_time"]).sort_index().total_proceeds.to_numpy()).__abs__().max()),
           "incomplete_trajectories_by_strategy": {s: int((~C[s]).sum()) for s in ALL_IDS},
           "same_windows_for_every_strategy": bool(traj.groupby("strategy").size().nunique() == 1)}
    last = kids[kids.decision_index == kids.decision_index.max()]
    chk["terminal_request_equals_remaining_violations"] = int(
        (last.requested_quantity - last.remaining_inventory_before).abs().gt(1e-9).sum())
    ok = C.all(axis=1)
    chk["oracle_below_any_strategy_when_all_complete"] = {
        s: int((P.loc[ok, "oracle"] < P.loc[ok, s] - 1e-9).sum()) for s in ALL_IDS if s != "oracle"}
    chk["rollout_and_mpc_with_persistence_equal_twap_max_abs_usd"] = {
        s: float((P[s] - P["twap"]).abs().max()) for s in ("rollout+persistence", "mpc+persistence")
        if s in P.columns}
    # compare with the saved oracle experiment (same day, same windows)
    f = HERE.parent / "oracle" / "results" / "paired_windows.csv.gz"
    if f.exists() and not meta.get("smoke"):
        o = pd.read_csv(f)
        o = o[o.day == CFG["day"]].set_index(["N", "starting_time"]).sort_index()
        if len(o):
          chk["twap_matches_saved_oracle_experiment_max_abs_usd"] = float(
            (o.twap_total_proceeds - P["twap"].reindex(o.index)).abs().max())
          chk["oracle_matches_saved_oracle_experiment_max_abs_usd"] = float(
            (o.oracle_total_proceeds - P["oracle"].reindex(o.index)).abs().max())
    return chk


# ---------------------------------------------------------------------------------------------------- plots
def _lines(ax, S, col, ids, ylabel=None):
    for sid in ids:
        d = S[S.strategy == sid].sort_values("N")
        ax.plot(d.N, d[col], label=label(sid), **style(sid))
    ax.set_xlabel("parent quantity N (shares)")
    if ylabel:
        ax.set_ylabel(ylabel)


def plots(T_, traj, kids, logs):
    PLOTS.mkdir(parents=True, exist_ok=True)
    S, pt, pp = T_["summary_by_strategy_N"], T_["paired_vs_twap"], T_["paired_vs_persistence"]
    Ns = sorted(S.N.unique())
    S = S.assign(quality=-S.is_parent_bps_mean)
    ptn = pt[pt.N != "all"].assign(N=lambda d: d.N.astype(int))
    ppn = pp[pp.N != "all"].assign(N=lambda d: d.N.astype(int))
    note = "Validation day 2019-07-30, rho = 0, T = 10 s, dt = 1 s. Oracle = perfect foresight (non-causal)."

    fig, ax = plt.subplots(figsize=(9.5, 5))
    _lines(ax, S, "quality", ALL_IDS, "execution quality = - mean parent IS vs arrival mid (bps, higher = better)")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("1. Execution quality vs N\n" + note, fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "1_execution_quality_vs_N.png")
    plt.close(fig)

    for fname, col, yl, ttl in (("2_extra_usd_vs_twap_vs_N.png", "extra_usd_mean", "mean extra proceeds over TWAP ($)", "2"),
                                ("3_extra_bps_vs_twap_vs_N.png", "extra_bps_mean",
                                 "mean extra proceeds over TWAP (bps of arrival notional)", "3")):
        fig, ax = plt.subplots(figsize=(9.5, 5))
        ax.axhline(0, color=INK, lw=2.2, label="TWAP (= 0)")
        for sid in [s for s in ALL_IDS if s not in ("twap",)]:
            d = ptn[ptn.strategy == sid].sort_values("N")
            ax.plot(d.N, d[col], label=label(sid), **style(sid))
        ax.set_xlabel("parent quantity N (shares)")
        ax.set_ylabel(yl)
        ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_title(f"{ttl}. Extra proceeds over TWAP vs N (paired windows)\n" + note, fontsize=9)
        fig.tight_layout()
        fig.savefig(PLOTS / fname)
        plt.close(fig)

    for a in ALGOS:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
        for ax, col, lo, hi, yl in ((axs[0], "extra_bps_mean", "extra_bps_ci95_low", "extra_bps_ci95_high",
                                     "extra proceeds over TWAP (bps)"),
                                    (axs[1], "extra_usd_mean", None, None, "extra proceeds over TWAP ($)")):
            ax.axhline(0, color=INK, lw=2.2, label="TWAP (= 0)")
            for f in FCS:
                d = ptn[ptn.strategy == f"{a}+{f}"].sort_values("N")
                st = style(f"{a}+{f}")
                ax.plot(d.N, d[col], label=FC_NAME[f], **st)
                if lo:
                    ax.fill_between(d.N, d[lo], d[hi], color=st["color"], alpha=.10 if f != "persistence" else .06, lw=0)
            d = ptn[ptn.strategy == "oracle"].sort_values("N")
            ax.plot(d.N, d[col], label="oracle (non-causal)", color=ORACLE_C, lw=1.4, ls="-.", alpha=.8)
            ax.set_xlabel("parent quantity N (shares)")
            ax.set_ylabel(yl)
        axs[0].legend(fontsize=8)
        fig.suptitle(f"4. {ALGO_NAME[a]}: persistence vs joint vs liquidity forecasting (bands: 95% block bootstrap)\n"
                     + note, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(PLOTS / f"4_{a}_forecasters_vs_N.png")
        plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, a in zip(axs, ALGOS):
        ax.axhline(0, color=INK, lw=1.5, label="same algorithm with persistence (= 0)")
        for f in ("joint_ridge", "liquidity_ridge"):
            d = ppn[ppn.strategy == f"{a}+{f}"].sort_values("N")
            st = style(f"{a}+{f}")
            ax.plot(d.N, d.extra_bps_mean, label=FC_NAME[f], **st)
            ax.fill_between(d.N, d.extra_bps_ci95_low, d.extra_bps_ci95_high, color=st["color"], alpha=.12, lw=0)
        ax.set_title(ALGO_NAME[a])
        ax.set_xlabel("parent quantity N (shares)")
    axs[0].set_ylabel("incremental proceeds over the persistence policy (bps)")
    axs[0].legend(fontsize=7)
    fig.suptitle("5. Incremental value of forecasting (learned minus same algorithm with persistence; 95% block bootstrap)\n"
                 + note, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(PLOTS / "5_incremental_vs_persistence_policy.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    _lines(axs[0], S, "completion_rate", ALL_IDS, "mean completion rate (filled / N)")
    _lines(axs[1], S, "full_completion_pct", ALL_IDS, "windows fully completed (%)")
    for ax in axs:
        ax.set_ylim(min(ax.get_ylim()[0], 0.999 if ax is axs[0] else 99.9), None)
    axs[1].legend(fontsize=6, ncol=2)
    fig.suptitle("6. Completion vs N (all strategies overlap if every order completes)\n" + note, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(PLOTS / "6_completion_vs_N.png")
    plt.close(fig)

    cf = T_["cumulative_fraction_sold"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, N in zip(axs, (Ns[0], Ns[len(Ns) // 2], Ns[-1])):
        for sid in ALL_IDS:
            d = cf[(cf.strategy == sid) & (cf.N == N)].sort_values("decision_index")
            ax.plot(d.decision_index, d.cum_frac, label=label(sid), **style(sid))
        ax.set_title(f"N = {N}")
        ax.set_xlabel("elapsed time since start (s; fills after decision k at k s)")
    axs[0].set_ylabel("mean cumulative fraction of inventory sold")
    axs[2].legend(fontsize=6, ncol=2, loc="lower right")
    fig.suptitle("7. Cumulative fraction sold vs elapsed time\n" + note, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(PLOTS / "7_cumulative_fraction_sold.png")
    plt.close(fig)
    examples(T_, traj, kids, logs)


def examples(T_, traj, kids, logs, N=1200):
    P = wide(traj, "total_proceeds")
    sid_main = "mpc+liquidity_ridge"
    ex = (P[sid_main] - P["twap"]).xs(N, level="N").sort_values()
    picks = [ex.index[int(len(ex) * f)] for f in (0.04, 0.5, 0.97)]
    tags = ["among the worst for MPC + liquidity", "median", "among the best for MPC + liquidity"]
    show = ["twap", "oracle", "greedy+persistence", "mpc+joint_ridge", "mpc+liquidity_ridge"]
    barc = {"twap": INK, "oracle": ORACLE_C, "greedy+persistence": ALGO_C["greedy"],
            "mpc+joint_ridge": "#8fdccb", "mpc+liquidity_ridge": ALGO_C["mpc"]}
    fig, axs = plt.subplots(3, 3, figsize=(15, 10.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.5, 1.1]})
    for j, (s, tag) in enumerate(zip(picks, tags)):
        K = kids[(kids.N == N) & (kids.starting_time == s)]
        tw = K[K.strategy == "twap"].sort_values("decision_index")
        x = tw.decision_index.to_numpy()
        ax = axs[0, j]
        ax.plot(x, tw.best_bid_price, color=INK, marker="o", ms=3)
        ax.set_ylabel("best bid ($)")
        hh, mm = divmod(int(s) // 60, 60)
        gain = ex.loc[s]
        ax.set_title(f"{hh:02d}:{mm:02d}, N={N}, {tag}\nMPC+liquidity {gain:+.1f}$ vs TWAP", fontsize=9)
        ax.ticklabel_format(useOffset=False, axis="y")
        ax = axs[1, j]
        ax.bar(x, tw.top10_bid_depth, width=.9, color=GRIDC, label="visible depth, 10 levels")
        ax.bar(x, tw.best_bid_size, width=.9, color="#cce3fd", label="best-bid size")
        w = 0.8 / len(show)
        for i, sid in enumerate(show):
            d = K[K.strategy == sid].sort_values("decision_index")
            ax.bar(x + (i - (len(show) - 1) / 2) * w, d.requested_quantity, width=w * .92, color=barc[sid], label=label(sid))
        ax.set_ylim(0, max(K[K.strategy.isin(show)].requested_quantity.max(), tw.best_bid_size.max()) * 1.5)
        ax.set_ylabel("child order quantity / liquidity (shares)")
        ax = axs[2, j]
        for sid in ("mpc+persistence", "mpc+joint_ridge", "mpc+liquidity_ridge"):
            d = K[K.strategy == sid].sort_values("decision_index")
            lg = logs[(logs.strategy == sid) & (logs.N == N) & (logs.starting_time == s)].sort_values("decision_index")
            real_future = d.proceeds.to_numpy()[::-1].cumsum()[::-1] - d.proceeds.to_numpy()   # decisions after k
            err = lg.predicted_future.to_numpy() - real_future
            ax.plot(lg.decision_index, err, label=label(sid), **style(sid))
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylabel("predicted - realised future proceeds ($)")
        ax.set_xlabel("decision k (s after start)")
    axs[1, 0].legend(fontsize=6, ncol=2, loc="upper left")
    axs[2, 0].legend(fontsize=7)
    fig.suptitle("8. Example trajectories: best bid, liquidity, child orders, and the forecast error of the predicted "
                 "future proceeds (MPC). Validation day, rho = 0. Oracle = non-causal.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PLOTS / "8_example_trajectories.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- main
def save(traj, kids, logs, meta, tables, chk):
    RES.mkdir(parents=True, exist_ok=True)
    traj.to_csv(RES / "trajectories.csv.gz", index=False, compression="gzip")
    kids.to_parquet(RES / "child_decisions.parquet", compression="zstd", index=False)
    logs.to_parquet(RES / "decision_logs.parquet", compression="zstd", index=False)
    for k, v in tables.items():
        if not k.startswith("_"):
            v.to_csv(RES / f"{k}.csv", index=False)
    (RES / "run_meta.json").write_text(json.dumps({"config": CFG, "meta": meta, "checks": chk}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--day", default=None, help="override config day (e.g. a held-out day); outputs go to results_<day>/")
    a = ap.parse_args()
    if a.day:
        global RES, PLOTS
        CFG["day"] = a.day
        RES, PLOTS = HERE / f"results_{a.day}", HERE / f"plots_{a.day}"
    if a.analyse_only:
        traj = pd.read_csv(RES / "trajectories.csv.gz")
        kids = pd.read_parquet(RES / "child_decisions.parquet")
        logs = pd.read_parquet(RES / "decision_logs.parquet")
        meta = json.loads((RES / "run_meta.json").read_text())["meta"]
    else:
        traj, kids, logs, meta = run_all(a.jobs, a.smoke)
    tables = analyse(traj, kids, logs, meta)
    chk = verification(traj, kids, meta)
    if not a.smoke:
        save(traj, kids, logs, meta, tables, chk)
        plots(tables, traj, kids, logs)
    print(json.dumps(chk, indent=1, default=float))
    S = tables["paired_vs_twap"]
    print(S[S.N == "all"][["strategy", "n_windows", "extra_usd_mean", "extra_bps_mean", "extra_bps_ci95_low",
                          "extra_bps_ci95_high", "pct_better", "pct_equal", "pct_worse"]].round(3).to_string())
    print(tables["oracle_capture"].query("N == 'all'").round(2).to_string())


if __name__ == "__main__":
    main()
