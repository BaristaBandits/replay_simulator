"""Forecaster layer for the forecast-driven execution algorithms (rho = 0, causal).

Every forecaster exposes the same interface and returns PREDICTED DOLLAR PROCEEDS:

    forecaster.matrix(obs, horizons, quantities) -> (len(horizons), len(quantities)) dollars

where ``obs`` is the simulator ``Observation`` of the current decision and entry [i, j] is the predicted
proceeds of selling quantities[j] shares at time t + horizons[i], given everything observed up to t.
q = 0 gives exactly $0. NaN means "no forecast available" (never replaced by zero here; the policy layer
decides what to do and logs it). Horizons must be integers in 1..10 and quantities in [0, 1500]:
there is no extrapolation.

* ``PersistenceForecaster``      the future book equals the current book (exact sweep of the observed book)
* ``JointRidgeForecaster``       temporal ridge on the joint proceeds target (models/temporal_ridge_train2days)
* ``LiquidityRidgeForecaster``   temporal ridge on the depth-consumption cost, reconstructed as
                                 q * current_best_bid * (1 - predicted_cost_bps / 1e4)
                                 (models/liquidity_ridge_temporal_train2days)

The learned models need the previous 31 one-second books. ``CausalHistory`` builds them from the
historical books at integer seconds t - 30 ... t (the simulator's "latest snapshot at or before the time"
rule) and refuses to touch anything later than t. At rho = 0 the observed book equals the historical book,
so predictions depend only on t and are cached per decision time (the cache is valid at rho = 0 only).
"""
import time
from pathlib import Path

import numpy as np

from lobster_replay import features as FE
from lobster_replay import liquidity_forecaster as LF
from lobster_replay import proceeds_forecaster as PF
from lobster_replay import temporal_features as TF
from lobster_replay import temporal_forecaster as TFC
from lobster_replay.simulation import latest_snapshot_index

HORIZONS = tuple(range(1, 11))
MAX_QUANTITY = 1500
TRAIN_DAYS = ["2019-01-30", "2019-03-27"]
JOINT_DIR = "models/temporal_ridge_train2days"
LIQUIDITY_DIR = "models/liquidity_ridge_temporal_train2days"


# -- exact proceeds of the observed (current) book ------------------------------------------------------
def book_proceeds(prices, sizes, quantities):
    """Exact proceeds ($) of selling each quantity into a bid book by price priority, and whether the book
    is deep enough. prices descending, sizes may be fractional. NaN proceeds where depth is insufficient."""
    p = np.asarray(prices, float)
    s = np.asarray(sizes, float)
    q = np.atleast_1d(np.asarray(quantities, float))
    if len(s) == 0:
        return np.where(q == 0, 0.0, np.nan), q == 0
    C, P = np.cumsum(s), np.cumsum(s * p)
    j = np.minimum(np.searchsorted(C, q, side="left"), len(C) - 1)
    prevC = np.where(j > 0, C[np.maximum(j - 1, 0)], 0.0)
    prevP = np.where(j > 0, P[np.maximum(j - 1, 0)], 0.0)
    ok = q <= C[-1] + 1e-9
    return np.where(ok, prevP + (q - prevC) * p[j], np.nan), ok


def visible_depth(sizes):
    """Whole shares available in the observed book."""
    return int(np.floor(np.sum(sizes) + 1e-9))


def check_request(horizons, quantities):
    hs = np.atleast_1d(np.asarray(horizons, float))
    qs = np.atleast_1d(np.asarray(quantities, float))
    if np.any(hs != np.round(hs)) or np.any(hs < 1) or np.any(hs > HORIZONS[-1]):
        raise ValueError(f"horizons must be integers in 1..{HORIZONS[-1]}; got {hs.tolist()[:5]}")
    if np.any(qs < 0) or np.any(qs > MAX_QUANTITY):
        raise ValueError(f"quantities must lie in [0, {MAX_QUANTITY}]; got min {qs.min()}, max {qs.max()}")
    return hs.astype(int), qs


# -- causal history ----------------------------------------------------------------------------------
class FastHistory(TFC.BookHistory):
    """A ready-made 31-second history (arrays built in one vectorised step); same interface as BookHistory."""

    def __init__(self, t_last, arrays):
        self.t_last, self._arrays = int(t_last), arrays
        self.maxlen = TF.MAX_LOOKBACK + 1

    def __len__(self):
        return self._arrays[0].shape[0]

    def arrays(self):
        return self._arrays

    def event_matrix(self):
        raise ValueError("event features are not used by the ridge forecasters")


class CausalHistory:
    """Builds the previous 31 one-second books from the raw historical orderbook array, using only
    snapshots with time <= t. ``max_time_read`` records the latest snapshot time ever touched."""

    def __init__(self, orderbook, times):
        self.orderbook = orderbook
        self.times = np.asarray(times, float)
        self.max_time_read = -np.inf

    def at(self, t):
        if float(t) != int(t):
            raise ValueError("history is built on the one-second grid; decision time must be an integer second")
        secs = np.arange(int(t) - TF.MAX_LOOKBACK, int(t) + 1)
        if secs[0] < self.times[0]:
            raise ValueError("not enough warm-up before the first snapshot")
        idx = np.searchsorted(self.times, secs, side="right") - 1
        if self.times[idx].max() > t:                         # structurally impossible; guards edits
            raise RuntimeError("history would read a future snapshot")
        self.max_time_read = max(self.max_time_read, float(self.times[idx].max()))
        return FastHistory(t, FE.arrays_from_rows(self.orderbook[idx]))


# -- forecasters ------------------------------------------------------------------------------------
class PersistenceForecaster:
    name = "persistence"
    compute_seconds = 0.0                                      # nothing is learned or cached

    def matrix(self, obs, horizons, quantities):
        hs, qs = check_request(horizons, quantities)
        R, _ = book_proceeds(obs.bid_prices, obs.bid_sizes, qs)
        return np.tile(R, (len(hs), 1))

    def take_compute_seconds(self):
        return 0.0


class _RidgeForecaster:
    """Shared wrapper: model grid (10 horizons x model quantities) computed once per decision time from the
    causal history, then interpolated linearly in dollars with the anchor (0, $0) (no extrapolation)."""
    name = None
    model_dir = None
    reconstruction = None

    def __init__(self, provider, directory=None, expect_train_days=TRAIN_DAYS):
        self.model = self._load(Path(directory or self.model_dir))
        cfg = self.model.config
        if expect_train_days is not None and (cfg.get("train_days") != list(expect_train_days) or cfg.get("role") != "validation"):
            raise ValueError(f"{self.name}: refusing a model that was not trained on {expect_train_days} only "
                             f"(train_days={cfg.get('train_days')}, role={cfg.get('role')})")
        self.provider = provider
        self.cache = {}
        self._pending = 0.0
        self.compute_seconds = 0.0
        self.n_computed = 0

    def grid(self, t):
        g = self.cache.get(t)
        if g is None:
            t0 = time.perf_counter()
            g = self.model._grid_dollars(self.provider.at(t), np.arange(1, HORIZONS[-1] + 1, dtype=float))
            dt = time.perf_counter() - t0
            self.cache[t] = g
            self._pending += dt
            self.compute_seconds += dt
            self.n_computed += 1
        return g

    def take_compute_seconds(self):
        s, self._pending = self._pending, 0.0
        return s

    def matrix(self, obs, horizons, quantities):
        hs, qs = check_request(horizons, quantities)
        grid = self.grid(obs.time)[hs - 1]
        return PF.interpolate_proceeds(self.model.quantities, grid, qs)


class JointRidgeForecaster(_RidgeForecaster):
    name = "joint_ridge"
    model_dir = JOINT_DIR

    @staticmethod
    def _load(d):
        return TFC.TemporalProceedsForecaster.load(d)


class LiquidityRidgeForecaster(_RidgeForecaster):
    name = "liquidity_ridge"
    model_dir = LIQUIDITY_DIR

    @staticmethod
    def _load(d):
        return LF.LiquidityForecaster.load(d)


class CallableForecaster:
    """Test double: fn(obs, horizons, quantities) -> dollars (any values, NaN allowed)."""
    compute_seconds = 0.0

    def __init__(self, fn, name="callable"):
        self.fn, self.name = fn, name

    def matrix(self, obs, horizons, quantities):
        hs, qs = check_request(horizons, quantities)
        out = np.asarray(self.fn(obs, hs, qs), float).copy()
        out[:, qs == 0] = 0.0
        return out

    def take_compute_seconds(self):
        return 0.0


def make_forecasters(provider, names=("persistence", "joint_ridge", "liquidity_ridge")):
    out = {}
    for n in names:
        out[n] = {"persistence": lambda: PersistenceForecaster(),
                  "joint_ridge": lambda: JointRidgeForecaster(provider),
                  "liquidity_ridge": lambda: LiquidityRidgeForecaster(provider)}[n]()
    return out
