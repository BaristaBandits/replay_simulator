"""Classical execution baselines (no forecasting, causal), plugged into the unchanged replay simulator.

    exp_front       q_i ~ exp(-alpha i)                       (QRM-inspired front-loading)
    exp_back        q_i ~ exp(+alpha i)                       (back-loading)
    u_shape         q_0 = q_{K-1} = N / (2 + (K-2)(1-a)),  q_i = N (1-a) / (2 + (K-2)(1-a)),  a = exp(-kappa dt)
                    (Obizhaeva-Wang-inspired)
    depth_adaptive  q = min(x, max(0.5 w, min(D, 2 w))),  w = x / K_remaining,  D = best-bid size

The exponential and U-shaped schedules are LITERATURE-INSPIRED scheduling baselines: they borrow the shape of the
optimal trading trajectories of those papers but are run in our replay environment, not in the papers' models.

Conventions (identical for every strategy here)
  * integer quantities: fractional schedules are converted with the largest-remainder method (floor, then the
    shares left over go to the largest fractional parts, ties to the earlier instant), so the schedule sums to N;
  * a decision never requests more than the remaining inventory, and partial fills are not carried by the
    schedule itself -- instead the FINAL decision requests everything still unsold (terminal liquidation);
  * depth_adaptive: the formula is evaluated in real numbers with w = x / K, the result is rounded to the nearest
    integer (half up) and capped by x; at the final decision it requests all remaining inventory.
"""
import math

import numpy as np

from lobster_replay.strategies import Strategy


def largest_remainder(weights, N):
    """Integer allocation of N proportional to weights (sums exactly to N; ties go to the earlier index)."""
    w = np.asarray(weights, float)
    raw = N * w / w.sum()
    q = np.floor(raw + 1e-12).astype(np.int64)
    short = int(N - q.sum())
    if short:
        order = np.lexsort((np.arange(len(w)), -(raw - q)))      # larger fractional part first, then earlier index
        q[order[:short]] += 1
    return q


def exp_weights(K, alpha, front=True):
    i = np.arange(K, dtype=float)
    return np.exp(-alpha * i) if front else np.exp(alpha * i)


def u_weights(K, kappa, dt):
    a = math.exp(-kappa * dt)
    if K == 1:
        return np.array([1.0])
    if K == 2:
        return np.array([1.0, 1.0])
    denom = 2 + (K - 2) * (1 - a)
    return np.array([1.0] + [(1 - a)] * (K - 2) + [1.0]) / denom      # fractions of N (sum = 1)


class ScheduleStrategy(Strategy):
    """Fixed integer schedule; the last decision sells whatever is left."""

    def weights(self, K):
        raise NotImplementedError

    def reset(self, parent_quantity, n_decisions):
        super().reset(parent_quantity, n_decisions)
        self.schedule = [int(v) for v in largest_remainder(self.weights(int(n_decisions)), int(parent_quantity))]

    def decide(self, obs):
        if obs.decision_index == obs.n_decisions - 1:
            return int(obs.remaining)
        return int(min(self.schedule[obs.decision_index], obs.remaining))


class ExpFront(ScheduleStrategy):
    name = "exp_front"

    def __init__(self, alpha=0.25):
        self.alpha = float(alpha)

    def weights(self, K):
        return exp_weights(K, self.alpha, True)


class ExpBack(ScheduleStrategy):
    name = "exp_back"

    def __init__(self, alpha=0.25):
        self.alpha = float(alpha)

    def weights(self, K):
        return exp_weights(K, self.alpha, False)


class UShape(ScheduleStrategy):
    name = "u_shape"

    def __init__(self, kappa=0.5, dt=1.0):
        self.kappa, self.dt = float(kappa), float(dt)

    def weights(self, K):
        return u_weights(K, self.kappa, self.dt)


class DepthAdaptiveTWAP(Strategy):
    name = "depth_adaptive"

    def decide(self, obs):
        x = int(obs.remaining)
        K = int(obs.n_decisions - obs.decision_index)
        if x <= 0:
            return 0
        if K == 1:
            return x
        w = x / K
        depth = float(obs.best_bid_size) if np.isfinite(obs.best_bid_size) else 0.0
        q = min(float(x), max(0.5 * w, min(depth, 2.0 * w)))
        return int(min(x, math.floor(q + 0.5)))


def make_baseline(name, dt=1.0):
    """Fixed parameters of this experiment (not tuned)."""
    return {"exp_front": lambda: ExpFront(0.25), "exp_back": lambda: ExpBack(0.25),
            "u_shape": lambda: UShape(0.5, dt), "depth_adaptive": lambda: DepthAdaptiveTWAP()}[name]()
