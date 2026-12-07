"""PERFECT-FORESIGHT ORACLE: a non-causal execution benchmark (rho = 0 only).

This is NOT a trading strategy. It looks at every future decision snapshot of the execution
window before choosing the schedule, which no real algorithm can do. It measures the largest
improvement over TWAP that any schedule could achieve on the same decision timestamps.

Why the greedy rule is globally optimal at rho = 0
--------------------------------------------------
In the Model B simulator, S_k = (1 - rho) H_k + rho P_k. Our trades only reduce the shadow book
P, so at rho = 0 every child order sells into the untouched historical book H_k (the latest
snapshot at or before decision time t_k). Child k's proceeds are then f_k(q) = sum of the q
highest bid "share prices" in H_k, which does not depend on other children. Each f_k is concave
and piecewise linear: its marginal price is non-increasing in q. Maximising sum_k f_k(q_k)
subject to sum_k q_k <= N, with 0 <= q_k <= depth(H_k) and integer q_k, is a separable concave
resource allocation problem. Taking the N highest-priced shares across all decision snapshots is
therefore optimal. Within one snapshot, the chosen shares are a price prefix of its book, so
selling q_k by price priority realises exactly the chosen fills.

Notes
* Selling more shares always raises proceeds (prices > 0). If the window's total visible depth
  is below N, the oracle sells all of it, and the order is reported as incomplete.
* If no new historical snapshot arrives between two decisions, both decisions see the same book
  H. At rho = 0 the simulator replenishes fully, so the oracle may sell that liquidity at both
  decisions, exactly as TWAP may.
* Ties in price are broken towards the earlier decision, then the better level.
"""
import math

import numpy as np

from lobster_replay.impact import bid_side
from lobster_replay.runner import decision_times
from lobster_replay.simulation import latest_snapshot_index
from lobster_replay.strategies import Strategy

ORACLE_LABEL = "oracle (perfect foresight, non-causal)"


def decision_books(orderbook, times, start, T, dt):
    """Historical bid books (raw integer prices desc, integer sizes) that the simulator executes
    against at each decision when rho = 0: the latest snapshot at or before each decision time."""
    out = []
    for t in decision_times(start, T, dt):
        p, s, _ = bid_side(orderbook[latest_snapshot_index(times, t)])
        out.append((p.astype(np.int64), s.astype(np.int64)))
    return out


def oracle_schedule(books, N):
    """Greedy top-N allocation across decision books.

    books: list of (prices desc, integer sizes), one per decision.
    Returns (schedule list[int], planned proceeds in raw price units (int), planned fills
    [(k, price, shares)])."""
    N = int(N)
    if N < 0:
        raise ValueError("N must be non-negative")
    cand = [(-int(p), k, lev, int(s)) for k, (ps, ss) in enumerate(books)
            for lev, (p, s) in enumerate(zip(ps, ss)) if s > 0]
    cand.sort()
    q = [0] * len(books)
    rem, proceeds, fills = N, 0, []
    for neg_p, k, lev, s in cand:
        if rem == 0:
            break
        take = min(rem, s)
        q[k] += take
        rem -= take
        proceeds += take * -neg_p
        fills.append((k, -neg_p, take))
    return q, proceeds, fills


class OracleSchedule(Strategy):
    """Replays a precomputed oracle schedule through the existing simulator (non-causal)."""
    name = "oracle"

    def __init__(self, schedule):
        self.schedule = [int(x) for x in schedule]

    def reset(self, parent_quantity, n_decisions):
        super().reset(parent_quantity, n_decisions)
        if len(self.schedule) != n_decisions or sum(self.schedule) > parent_quantity:
            raise ValueError("oracle schedule does not match the trajectory")

    def decide(self, obs):
        return min(self.schedule[obs.decision_index], obs.remaining)


# -- reference solvers for verification (small problems only) --------------------------------------
def child_value(prices, sizes, q):
    """f_k(q): proceeds of selling q into one book by price priority (raw units)."""
    rem, v = int(q), 0
    for p, s in zip(prices, sizes):
        f = min(rem, int(s))
        v += f * int(p)
        rem -= f
        if rem == 0:
            break
    return v if rem == 0 else -math.inf          # infeasible: more than the visible depth


def dp_optimum(books, N):
    """Exact dynamic programme over decisions: V_k(r) = max_q f_k(q) + V_{k+1}(r - q),
    maximising proceeds of selling exactly min(N, total depth) shares."""
    depth = [int(np.sum(s)) for _, s in books]
    target = min(int(N), sum(depth))
    K = len(books)
    V = [0] + [-math.inf] * target                 # after the last decision: must have r == 0
    for k in range(K - 1, -1, -1):
        f = [child_value(*books[k], q) for q in range(min(depth[k], target) + 1)]
        V = [max(f[q] + V[r - q] for q in range(min(r, len(f) - 1) + 1)) for r in range(target + 1)]
    return V[target]


def brute_force_optimum(books, N):
    """Enumerate every integer schedule with sum = min(N, total depth) (tiny problems only)."""
    import itertools
    depth = [int(np.sum(s)) for _, s in books]
    target = min(int(N), sum(depth))
    best = -math.inf
    for qs in itertools.product(*[range(d + 1) for d in depth]):
        if sum(qs) == target:
            best = max(best, sum(child_value(*b, q) for b, q in zip(books, qs)))
    return best
