"""
Trajectory and batch experiment runner for the Model B simulator.

One trajectory = one parent sell order of N shares over one starting window:
  decisions at start + k*dt for k = 0 .. T/dt - 1 (exactly T/dt decisions, none at start + T);
  a fresh RhoChildBook and a freshly reset strategy for every trajectory; residual inventory
  at the deadline is recorded (not liquidated) and valued at the historical mid at start + T.
"""
import json
import math

import numpy as np
import pandas as pd

from .book import PRICE_SCALE
from .impact import bid_side
from .simulation import latest_snapshot_index, starting_times
from .strategies import Observation, make_strategy
from .twap_sweep import RhoChildBook

DUMMY_ASK = 9_999_999_999


def decision_times(start, T, dt):
    n = int(round(T / dt))
    if n <= 0 or not math.isclose(n * dt, T, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"T={T} must be a positive multiple of dt={dt}")
    return start + dt * np.arange(n)


def validate_starts(times, starts, horizons):
    """A start is valid if a snapshot exists at or before it and the data covers start + max(T)."""
    Tmax = max(horizons)
    valid, excluded = [], []
    for s in starts:
        if s < times[0]:
            excluded.append({"start": float(s), "reason": "no LOBSTER snapshot at or before the start time"})
        elif s + Tmax > times[-1]:
            excluded.append({"start": float(s), "reason": f"data ends at {times[-1]:.3f} < terminal time {s + Tmax:.3f}"})
        else:
            valid.append(float(s))
    return valid, excluded


def _hist_ask(row):
    p, s = row[0::4].astype(np.int64), row[1::4].astype(np.int64)
    ok = (s > 0) & (p > 0) & (p < DUMMY_ASK)
    return p[ok] / PRICE_SCALE, s[ok].astype(float)


def _hist_mid(row):
    bp, _, _ = bid_side(row)
    ap, _ = _hist_ask(row)
    return 0.5 * (bp[0] / PRICE_SCALE + ap[0]) if len(bp) and len(ap) else math.nan


def run_trajectory(orderbook, times, start, N, T, dt, rho, strategy, trajectory_id="", book_levels=10):
    """
    Run one parent order. Returns (summary, children, fills, levels):
      summary   parent-trajectory metrics (dict)
      children  one dict per child decision (book as seen by the strategy, execution outcome)
      fills     one dict per price level traded
      levels    the simulated bid book (top `book_levels` prices) seen at each decision
    """
    N = int(N)
    dec = decision_times(start, T, dt)
    j = latest_snapshot_index(times, start)
    book = RhoChildBook(*bid_side(orderbook[j]), rho)          # fresh Model B
    strategy.reset(N, len(dec))                                  # fresh strategy state
    arrival_mid = _hist_mid(orderbook[j])
    remaining, proceeds_total, last = N, 0.0, None
    children, fills_out, levels_out = [], [], []
    for k, t in enumerate(dec):
        jt = latest_snapshot_index(times, t)
        while j < jt:                                            # only snapshots <= decision time
            j += 1
            book.step(*bid_side(orderbook[j]))
        S = book.current()                                       # simulated book seen by the strategy
        bp = np.array([p for p, _ in S], dtype=float) / PRICE_SCALE
        bs = np.array([x for _, x in S], dtype=float)
        ap, as_ = _hist_ask(orderbook[j])
        best_bid = bp[0] if len(bp) else math.nan
        best_size = bs[0] if len(bs) else 0.0
        best_ask = ap[0] if len(ap) else math.nan
        obs = Observation(time=float(t), decision_index=k, n_decisions=len(dec), elapsed=float(t - start),
                          time_remaining=float(start + T - t), parent_quantity=N, remaining=remaining,
                          bid_prices=bp, bid_sizes=bs, ask_prices=ap, ask_sizes=as_, best_bid=best_bid,
                          best_bid_size=best_size if len(bs) else math.nan, best_ask=best_ask,
                          mid=0.5 * (best_bid + best_ask), spread=best_ask - best_bid,
                          depth5=float(bs[:5].sum()), depth10=float(bs[:10].sum()), last_execution=last)
        q = strategy.decide(obs)
        if not float(q).is_integer() or q < 0:
            raise ValueError(f"{type(strategy).__name__} returned {q!r}; must be a non-negative integer")
        q = int(q)
        if q > remaining:
            raise ValueError(f"{type(strategy).__name__} requested {q} > remaining inventory {remaining}")
        fills, unfilled, _ = book.trade(q) if q > 0 else ([], 0.0, S)
        filled = q - unfilled
        proceeds = sum(p * f for p, f in fills) / PRICE_SCALE
        before = remaining
        remaining = int(round(remaining - filled))
        proceeds_total += proceeds
        avg = proceeds / filled if filled else math.nan
        last = {"requested": q, "filled": filled, "avg_price": avg, "levels_touched": len(fills)}
        rank = {p: i + 1 for i, (p, _) in enumerate(S)}
        for p, f in fills:
            fills_out.append({"trajectory_id": trajectory_id, "decision_index": k, "fill_level": rank[p],
                              "fill_price": p / PRICE_SCALE, "fill_quantity": f, "fill_proceeds": p * f / PRICE_SCALE})
        H = book.sb.H
        for i, (p, x) in enumerate(S[:book_levels]):
            levels_out.append({"trajectory_id": trajectory_id, "decision_index": k, "level": i + 1,
                               "price": p / PRICE_SCALE, "quantity": x, "historical_quantity": H.get(p, 0)})
        exhausted = bool(fills) and len(S) > 0 and fills[0][0] == S[0][0] and fills[0][1] >= best_size - 1e-9
        children.append({"trajectory_id": trajectory_id, "decision_index": k, "decision_time": float(t),
                         "historical_snapshot_time": float(times[j]), "historical_snapshot_index": j,
                         "elapsed_time": obs.elapsed, "time_remaining": obs.time_remaining, "parent_quantity": N,
                         "remaining_inventory_before": before, "requested_quantity": q, "filled_quantity": filled,
                         "unfilled_quantity": unfilled, "remaining_inventory_after": remaining,
                         "best_bid_price": best_bid, "best_bid_size": best_size, "best_ask_price": best_ask,
                         "mid_price": obs.mid, "spread": obs.spread, "top5_bid_depth": obs.depth5,
                         "top10_bid_depth": obs.depth10, "average_execution_price": avg, "proceeds": proceeds,
                         "levels_touched": len(fills), "shares_beyond_best_bid": sum(f for _, f in fills[1:]),
                         # exhausting = the whole best-bid quantity was taken; beyond = traded at >= 2 prices
                         "best_bid_exhausted": exhausted, "executed_beyond_best_bid": len(fills) >= 2,
                         "insufficient_visible_depth": unfilled > 1e-9})
    # evaluation only (never shown to the strategy): historical mid at the snapshot <= start + T
    terminal_mid = _hist_mid(orderbook[latest_snapshot_index(times, start + T)])
    filled_total = N - remaining
    avg = proceeds_total / filled_total if filled_total else math.nan
    traded = [c for c in children if c["filled_quantity"] > 0]
    beyond = sum(c["shares_beyond_best_bid"] for c in children)
    summary = {"trajectory_id": trajectory_id, "rho": rho, "N": N, "T": T, "dt": dt, "starting_time": float(start),
               "arrival_mid": arrival_mid, "terminal_mid": terminal_mid,
               "mid_move_bps": (terminal_mid - arrival_mid) / arrival_mid * 1e4,
               "total_filled": filled_total, "total_unfilled": remaining, "completion_rate": filled_total / N,
               "fully_completed": remaining == 0, "total_proceeds": proceeds_total, "average_execution_price": avg,
               "is_exec_bps": (arrival_mid - avg) / arrival_mid * 1e4 if filled_total else math.nan,
               "is_parent_bps": (N * arrival_mid - (proceeds_total + remaining * terminal_mid)) / (N * arrival_mid) * 1e4,
               "shares_beyond_best_bid": beyond, "frac_filled_beyond_best_bid": beyond / filled_total if filled_total else math.nan,
               "avg_levels_touched": float(np.mean([c["levels_touched"] for c in traded])) if traded else 0.0,
               "n_decisions": len(dec), "n_children_traded": len(traded),
               "n_children_exhausting_best_bid": sum(c["best_bid_exhausted"] for c in children),
               "n_children_beyond_best_bid": sum(c["executed_beyond_best_bid"] for c in children),
               "n_insufficient_depth_events": sum(c["insufficient_visible_depth"] for c in children)}
    return summary, children, fills_out, levels_out


def strategy_label(spec):
    params = {k: v for k, v in spec.items() if k != "name"}
    return spec["name"] + ("(" + ",".join(f"{k}={v}" for k, v in params.items()) + ")" if params else ""), params


def run_experiment(orderbook, times, config):
    """
    config keys: N (list), T (list), dt (list), rho (list), strategies (list of {"name", ...params}),
    optional experiment_id and start_first / start_last / start_every (defaults: starting_times()).
    Every configuration uses the same validated starting windows. Returns a dict of DataFrames
    (trajectories, child_decisions, fills, book_levels) and the starting-window report.
    """
    exp_id = config.get("experiment_id", "experiment")
    starts = starting_times(config.get("start_first", 36000.0), config.get("start_last", 55800.0),
                            config.get("start_every", 60.0))
    valid, excluded = validate_starts(times, starts, config["T"])
    starts_report = {"n_candidates": len(starts), "n_valid": len(valid), "excluded": excluded, "valid_starts": valid}
    traj, children, fills, levels = [], [], [], []
    for spec in config["strategies"]:
        sname, params = strategy_label(spec)
        for N in config["N"]:
            for T in config["T"]:
                for dt in config["dt"]:
                    for rho in config["rho"]:
                        for s in valid:
                            pair = f"N={N}|T={T}|dt={dt}|rho={rho}|start={s:.0f}"
                            tid = f"{sname}|{pair}"
                            summ, ch, fl, lv = run_trajectory(orderbook, times, s, N, T, dt, rho, make_strategy(spec), tid)
                            traj.append({"experiment_id": exp_id, "strategy_name": sname,
                                         "strategy_params": json.dumps(params, sort_keys=True), "pair_id": pair, **summ})
                            children += ch; fills += fl; levels += lv
    out = {"trajectories": pd.DataFrame(traj), "child_decisions": pd.DataFrame(children),
           "fills": pd.DataFrame(fills), "book_levels": pd.DataFrame(levels)}
    return out, starts_report
