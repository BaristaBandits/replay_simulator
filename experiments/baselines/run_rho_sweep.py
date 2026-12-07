"""The baselines comparison repeated for positive impact persistence rho (0.3, 0.5, 0.7, 1.0).

    python experiments/baselines/run_rho_sweep.py [--rho 0.3 0.5 0.7 1.0] [--jobs 4]
    python experiments/baselines/run_rho_sweep.py --analyse-only

Everything is RE-SIMULATED at each rho (the saved forecast-driven results exist only for rho = 0): TWAP, immediate
execution, the four fixed-parameter baselines, the selected joint-ridge strategies and their persistence controls, and
the oracle. Same windows, N grid, T = 10 s, dt = 1 s; same models (trained on the first two days only); nothing is
tuned on any day. The better of TWAP rollout / MPC + joint ridge is re-selected for each rho on the validation day only.

Caveats that matter at rho > 0 (all stated in the report):
  * the learned forecasters were trained to predict the HISTORICAL book; they know nothing about the policy's own
    impact, so the joint-ridge strategies are impact-unaware here (they do see the true simulated book for the
    current proceeds). Persistence "controls" use the simulated book, so they no longer equal TWAP;
  * the oracle schedule is the rho = 0 perfect-foresight schedule executed at rho: it is NOT optimal and NOT an upper
    bound when rho > 0 (it ignores impact), so it is labelled accordingly.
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
for p in (ROOT, HERE, HERE.parent / "exec_forecast", HERE.parent / "oracle"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay import targets as T  # noqa: E402
from lobster_replay.runner import run_trajectory, validate_starts  # noqa: E402
from lobster_replay.simulation import starting_times  # noqa: E402
from oracle import OracleSchedule, decision_books, oracle_schedule  # noqa: E402

import baseline_strategies as B  # noqa: E402
import exec_forecasters as XF  # noqa: E402
import exec_policies as XP  # noqa: E402
import run_baselines as RB  # noqa: E402

CFG, DAYS, NS = RB.CFG, RB.DAYS, RB.NS
RHOS = [0.3, 0.5, 0.7, 1.0]
POL = {"rollout+joint_ridge": ("rollout", "joint_ridge"), "mpc+joint_ridge": ("mpc", "joint_ridge"),
       "rollout+persistence": ("rollout", "persistence"), "mpc+persistence": ("mpc", "persistence")}
ORACLE_LABEL_POS = "Oracle schedule (rho=0-optimal; not optimal at this rho)"
OUT = HERE / "results_rho"
_G = {}


def strategies(fcs, books, N):
    sched, _, _ = oracle_schedule(books, N)
    out = {"twap": RB.make("twap"), "immediate": RB.make("immediate")}
    out.update({b: RB.make(b) for b in RB.BASELINES if b != "immediate"})
    out["oracle"] = OracleSchedule(sched)
    out.update({k: XP.POLICIES[a](fcs[f], grid=10) for k, (a, f) in POL.items()})
    return out


def work(args):
    starts, rho = args
    ob, times = _G["ob"], _G["times"]
    prov = XF.CausalHistory(ob, times)
    fcs = XF.make_forecasters(prov, ["persistence", "joint_ridge"])
    traj, kids = [], []
    for s in starts:
        books = decision_books(ob, times, s, CFG["T"], CFG["dt"])
        for N in NS:
            for name, strat in strategies(fcs, books, N).items():
                summ, ch, _, _ = run_trajectory(ob, times, s, N, CFG["T"], CFG["dt"], rho, strat, f"{name}|{N}|{s}")
                traj.append({"strategy": name, "N": N, "starting_time": s, **{k: summ[k] for k in (
                    "total_proceeds", "total_filled", "total_unfilled", "completion_rate", "fully_completed",
                    "is_parent_bps", "arrival_mid", "terminal_mid", "shares_beyond_best_bid")}})
                kids += [{"strategy": name, "N": N, "starting_time": s, "decision_index": c["decision_index"],
                          "requested_quantity": c["requested_quantity"], "filled_quantity": c["filled_quantity"],
                          "remaining_inventory_before": c["remaining_inventory_before"], "proceeds": c["proceeds"]}
                         for c in ch]
    return traj, kids, prov.max_time_read


def simulate_day(day, rho, jobs):
    d = T.load_day(day)
    ob, times = d.orderbook.to_numpy(np.int64), d.times
    del d
    valid, _ = validate_starts(times, starting_times(CFG["start_first"], CFG["start_last"], CFG["start_every"]), [CFG["T"]])
    _G.update(ob=ob, times=times)
    chunks = [(valid[i::jobs * 3], rho) for i in range(jobs * 3) if valid[i::jobs * 3]]
    traj, kids = [], []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as ex:
        for a, b, _ in ex.map(work, chunks):
            traj += a
            kids += b
    t, k = pd.DataFrame(traj), pd.DataFrame(kids)
    return t.assign(day=day, rho=rho), k.assign(day=day, rho=rho)


def analyse(rho, traj, kids):
    RB.RES = OUT
    ISb, comp, full, unf, arr = RB.table_of(traj)
    sel, score = RB.select_strategy(ISb, arr)
    ctr = ["rollout+persistence", "mpc+persistence"]
    other = [c for c in CFG["selection"]["candidates"] if c != sel]
    allids = ["oracle"] + RB.BASELINES + ctr + [sel] + other
    M = RB.metrics(ISb, comp, full, unf, arr, allids)
    P = RB.paired_vs_baselines(ISb, comp, arr, sel, RB.BASELINES + ctr + ["twap"])
    S = RB.schedules(kids, ["twap"] + RB.BASELINES + ctr + ["oracle", sel])
    for df, name in ((M, "metrics_vs_twap"), (P, "selected_vs_baselines_paired"), (S, "average_child_schedules")):
        df.assign(rho=rho).to_csv(OUT / f"{name}_rho{rho:g}.csv", index=False)
    key = ["day", "N", "starting_time"]
    chk = dict(rho=rho, selected=sel, validation_scores_bps=score,
               inventory_conservation_max_abs=float((traj.total_filled + traj.total_unfilled - traj.N).abs().max()),
               proceeds_accounting_max_abs=float((kids.groupby(["strategy", "day", "N", "starting_time"]).proceeds.sum().sort_index().to_numpy()
                                                  - traj.set_index(["strategy", "day", "N", "starting_time"]).sort_index().total_proceeds.to_numpy()).__abs__().max()),
               incomplete_trajectories={s: int((~full[s]).sum()) for s in full.columns},
               n_trajectories=len(traj),
               final_decision_requests_all_remaining_violations={
                   s: int((lambda k: (k.requested_quantity != k.remaining_inventory_before).sum())(
                       kids[(kids.strategy == s) & (kids.decision_index == kids.decision_index.max())]))
                   for s in RB.BASELINES + ["oracle"] + list(POL)})
    (OUT / f"checks_rho{rho:g}.json").write_text(json.dumps(chk, indent=1, default=float))
    RB.figure(M, sel, OUT / f"baselines_comparison_rho{str(rho).replace('.', 'p')}", rho=rho, oracle_label=ORACLE_LABEL_POS)
    return M, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, nargs="*", default=RHOS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    allM = []
    for rho in a.rho:
        t0 = time.time()
        f_t, f_k = OUT / f"trajectories_rho{rho:g}.csv.gz", OUT / f"child_decisions_rho{rho:g}.parquet"
        if a.analyse_only and f_t.exists():
            traj, kids = pd.read_csv(f_t), pd.read_parquet(f_k)
        else:
            parts = [simulate_day(d, rho, a.jobs) for d in DAYS]
            traj, kids = pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])
            traj.to_csv(f_t, index=False, compression="gzip")
            kids.to_parquet(f_k, compression="zstd", index=False)
        M, chk = analyse(rho, traj, kids)
        allM.append(M.assign(rho=rho))
        print(f"rho={rho:g} done in {time.time() - t0:.0f}s; selected={chk['selected']}; incomplete="
              f"{ {k: v for k, v in chk['incomplete_trajectories'].items() if v} }", flush=True)
    pd.concat(allM).to_csv(OUT / f"summary_all_rho_{'_'.join(f'{r:g}' for r in a.rho)}.csv", index=False)


if __name__ == "__main__":
    main()
