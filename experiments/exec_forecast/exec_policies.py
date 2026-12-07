"""Forecast-driven execution policies (rho = 0). All are CAUSAL: they see only the simulator Observation
(plus, for the learned forecasters, the previous 31 one-second historical books up to the decision time).

At every decision, with x = remaining inventory and K = remaining selling opportunities (including now):

  A  greedy        maximise  R_now(q) + F(h=1, x - q)                          sell the rest at t + 1
  B  TWAP rollout  maximise  R_now(q) + sum_j F(h=j, s_j),  s = twap_schedule(x - q, K - 1)
  C  MPC           maximise  R_now(q) + max over schedules of sum_j F(h=j, q_j), sum_j q_j = x - q
                   exact dynamic programme over the action grid (no concavity assumption needed)

Only the current action q is executed; the optimisation is repeated at the next instant with the ACTUAL
remaining inventory. R_now(q) is the exact proceeds of the observed book; F is a forecaster
(predicted dollar proceeds of selling a quantity h seconds ahead).

Action space
------------
Candidate current actions: 0, every multiple of ``grid`` (10) up to min(x, current visible depth D), the
TWAP quantity (so it can always be chosen), and x itself if D >= x. A non-multiple inventory (after a
partial fill) is handled exactly: non-final future stages sell multiples of ``grid`` and the FINAL future
stage sells whatever remains, so the total is exactly x - q (the remainder rides on the last stage, which
the policy liquidates anyway). At the last decision the policy requests all remaining inventory.

Tie-breaking: objectives within TIE_REL * |best| + TIE_ABS dollars are ties; among tied actions pick the one
closest to the current TWAP quantity ceil(x / K) = twap_schedule(x, K)[0], then the smaller quantity.

NaN forecasts (logged, never replaced by zero):
  * quantity not fillable in the CURRENT book (r > D): "insufficient current depth" -> the forecasted
    action that needs it is excluded;
  * quantity fillable now but forecast unavailable (e.g. an interpolation bracket is unfillable): exact
    current proceeds are used (persistence fallback), counted as an interpolation fallback.
If no complete schedule is feasible the policy sells min(TWAP quantity, depth) and records
``fallback_no_feasible``.
"""
import time

import numpy as np

from lobster_replay.strategies import Strategy, twap_schedule

from exec_forecasters import book_proceeds, visible_depth

GRID = 10
TIE_REL, TIE_ABS = 1e-10, 1e-9


def tolerance(best):
    return TIE_REL * max(1.0, abs(float(best))) + TIE_ABS


def pick(candidates, values, preferred):
    """Index of the chosen candidate and the number of tied optima; (None, 0) if none is feasible.
    NaN / -inf values are infeasible."""
    v = np.where(np.isfinite(values), values, -np.inf)
    if not np.isfinite(v).any():
        return None, 0
    best = v.max()
    tied = np.flatnonzero(v >= best - tolerance(best))
    order = np.lexsort((candidates[tied], np.abs(candidates[tied] - preferred)))
    return int(tied[order[0]]), int(len(tied))


def candidate_actions(x, depth, twap_q, grid=GRID):
    qmax = min(int(x), int(depth))
    A = set(range(0, qmax + 1, grid)) | {0, int(twap_q)}
    if x <= depth:
        A.add(int(x))
    return np.array(sorted(a for a in A if 0 <= a <= qmax), dtype=np.int64)


# -- forecasts as seen by the optimiser -------------------------------------------------------------------
class Resolved:
    """Forecast values for one decision, with the NaN rules applied and counted."""

    def __init__(self, forecaster, obs, depth):
        self.forecaster, self.obs, self.depth = forecaster, obs, int(depth)
        self.cells = self.depth_nan = self.interp_fallback = 0
        self.seconds = 0.0

    def __call__(self, horizons, quantities):
        hs = np.atleast_1d(np.asarray(horizons))
        qs = np.atleast_1d(np.asarray(quantities, float))
        t0 = time.perf_counter()
        out = np.array(self.forecaster.matrix(self.obs, hs, qs), float, copy=True)
        self.seconds += time.perf_counter() - t0
        out[:, qs == 0] = 0.0
        nan = np.isnan(out)
        too_deep = (qs > self.depth)[None, :]
        use_exact = nan & ~too_deep
        if use_exact.any():
            R, _ = book_proceeds(self.obs.bid_prices, self.obs.bid_sizes, qs)
            out = np.where(use_exact, np.broadcast_to(R[None, :], out.shape), out)
        self.cells += int((qs > 0).sum()) * len(hs)
        self.depth_nan += int((nan & too_deep).sum())
        self.interp_fallback += int(use_exact.sum())
        return out                                           # NaN left only where depth is insufficient


def _neg_inf(a):
    return np.where(np.isnan(a), -np.inf, a)


def maxplus(a, w):
    """result[i] = max over 0 <= k <= i of a[k] + w[i - k]  (a, w of equal length)."""
    n = len(a)
    ii, kk = np.arange(n)[:, None], np.arange(n)[None, :]
    return np.where(kk <= ii, a[None, :] + w[np.maximum(ii - kk, 0)], -np.inf).max(axis=1)


# -- predicted FUTURE value of each candidate action ----------------------------------------------------------
def future_greedy(x, K, A, F, grid=GRID):
    return F([1], x - A)[0]


def future_rollout(x, K, A, F, grid=GRID):
    J = K - 1
    S = np.array([twap_schedule(int(r), J) for r in (x - A)])             # (nA, J)
    uniq = np.unique(S)
    M = F(np.arange(1, J + 1), uniq)                                       # (J, nu)
    return M[np.arange(J)[None, :], np.searchsorted(uniq, S)].sum(axis=1)  # NaN if any slice is infeasible


def future_mpc(x, K, A, F, grid=GRID):
    """Exact DP over the lattice. Stage j (horizon j) for j < J sells a multiple of ``grid``; the final stage J
    sells the remainder. W_j(r) = best predicted proceeds of stages j..J holding r shares."""
    J, g = K - 1, int(grid)
    rem = x - A
    classes = sorted({int(r % g) for r in rem if r > 0})                   # lattice classes of the remainders
    stage_q = g * np.arange(0, x // g + 1)
    final_q = {c: c + g * np.arange(0, (x - c) // g + 1) for c in classes}
    allq = np.unique(np.concatenate([stage_q] + list(final_q.values()))) if classes else stage_q
    M = F(np.arange(1, J + 1), allq)
    ix = lambda q: np.searchsorted(allq, q)
    W1 = {}
    for c, r in final_q.items():
        m = len(r) - 1
        W = _neg_inf(M[J - 1, ix(r)])                                      # final stage: sell all that remains
        for j in range(J - 1, 0, -1):
            W = maxplus(_neg_inf(M[j - 1, ix(stage_q[:m + 1])]), W)
        W1[c] = W
    out = np.zeros(len(A))
    for i, r in enumerate(rem):
        if r > 0:
            c = int(r % g)
            out[i] = W1[c][int((r - c) // g)]
    return np.where(np.isfinite(out), out, np.nan)


FUTURE = {"greedy": future_greedy, "rollout": future_rollout, "mpc": future_mpc}


# -- policies ------------------------------------------------------------------------------------------
class ForecastPolicy(Strategy):
    algo = None

    def __init__(self, forecaster, grid=GRID):
        self.forecaster, self.grid = forecaster, int(grid)
        self.log = []

    def reset(self, parent_quantity, n_decisions):
        super().reset(parent_quantity, n_decisions)
        self.log = []

    def decide(self, obs):
        t_start = time.perf_counter()
        x, K = int(obs.remaining), int(obs.n_decisions - obs.decision_index)
        rec = {"decision_index": obs.decision_index, "time": float(obs.time), "x": x, "K": K,
               "optimised": False, "fallback_no_feasible": False, "n_candidates": 0, "n_excluded": 0,
               "n_tied": 0, "cells": 0, "depth_nan": 0, "interp_fallback": 0, "predicted_future": np.nan,
               "predicted_total": np.nan, "twap_q": np.nan, "depth": np.nan}
        self.log.append(rec)
        if x <= 0:
            rec["q"] = 0
            return 0
        if K == 1:                                           # last opportunity: attempt to liquidate everything
            rec["q"] = x
            rec["terminal_liquidation"] = True
            return x
        D = visible_depth(obs.bid_sizes)
        twap_q = min(int(twap_schedule(x, K)[0]), min(x, D))
        A = candidate_actions(x, D, twap_q, self.grid)
        cur, _ = book_proceeds(obs.bid_prices, obs.bid_sizes, A)
        F = Resolved(self.forecaster, obs, D)
        fut = FUTURE[self.algo](x, K, A, F, self.grid)
        total = cur + fut
        j, ties = pick(A, total, twap_q)
        if j is None:                                        # no complete schedule is feasible
            q = int(twap_q)
            rec["fallback_no_feasible"] = True
        else:
            q = int(A[j])
            rec.update(predicted_future=float(fut[j]), predicted_total=float(total[j]))
        rec.update(optimised=True, q=q, twap_q=twap_q, depth=D, n_candidates=len(A),
                   n_excluded=int(np.isnan(total).sum()), n_tied=ties, cells=F.cells, depth_nan=F.depth_nan,
                   interp_fallback=F.interp_fallback, current_proceeds=float(book_proceeds(
                       obs.bid_prices, obs.bid_sizes, [q])[0][0]),
                   t_forecast_s=F.seconds, t_forecast_compute_s=self.forecaster.take_compute_seconds(),
                   t_decision_s=time.perf_counter() - t_start)
        return q


class Greedy(ForecastPolicy):
    algo = "greedy"


class TwapRollout(ForecastPolicy):
    algo = "rollout"


class MPC(ForecastPolicy):
    algo = "mpc"


POLICIES = {"greedy": Greedy, "rollout": TwapRollout, "mpc": MPC}
