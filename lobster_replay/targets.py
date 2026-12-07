"""Execution curves on a one-second grid and future forecasting targets (Phase 1).

Units
-----
* Raw LOBSTER prices are integer dollars x 10,000; everything stored here is in dollars
  (prices, revenue, notional) or shares (depth, filled quantity).
* Costs are in basis points: ``cost_bps = (mid * F - R) / (mid * F) * 1e4`` uses the filled
  quantity F, so a partial fill is costed on what was actually sold.

Grid and alignment
------------------
``build_curves`` samples one trading day at integer seconds ``t`` and takes the last
orderbook row with timestamp <= t (the simulator's ``latest_snapshot_index`` rule). Future
labels are never stored: ``future_index`` finds, within one day, the row whose time is
exactly ``t + h``; rows without one (end of day) get NaN targets. Frames for several days
are only ever aligned day by day.

Decomposition (seller's view, positive = worse)
-----------------------------------------------
Selling q at t + h, priced against the mid at t:
``cost_rel_t = price_part + liquidity_part`` exactly, with
``price_part = (mid_t - mid_{t+h}) / mid_t`` and
``liquidity_part = (mid_{t+h} / mid_t) * cost_{t+h}`` (cost at t + h against its own mid).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .book import PRICE_SCALE
from .data import load_lobster

DAYS = ("2019-01-30", "2019-03-27", "2019-07-30", "2019-10-30", "2020-01-30")
DEV_DAYS = DAYS[:3]          # exploratory / model-design days
HOLDOUT_DAYS = DAYS[3:]      # reserved for final out-of-sample evaluation
QUANTITIES = tuple(range(100, 1501, 100))
DEPTH_LEVELS = (1, 3, 5, 10)
HORIZONS = tuple(range(1, 11))
SESSION = (34200, 57600)            # 09:30-16:00, seconds after midnight
ANALYSIS_WINDOW = (36000, 55800)    # 10:00-15:30, the simulator's start windows
DUMMY_ASK = 9_999_999_999


def day_paths(date, root="data/raw/itch/aapl", symbol="AAPL", levels=10):
    stem = Path(root) / f"{symbol}_{date}_{SESSION[0] * 1000}_{SESSION[1] * 1000}"
    return (Path(f"{stem}_message_{levels}.csv.gz"), Path(f"{stem}_orderbook_{levels}.csv.gz"))


def load_day(date, root="data/raw/itch/aapl"):
    return load_lobster(*day_paths(date, root), n_levels=10)


# -- order book arrays ---------------------------------------------------------------------
def bid_arrays(orderbook):
    """Raw bid prices and sizes (n, L), best first; unoccupied levels set to 0."""
    ob = np.asarray(orderbook, dtype=np.int64)
    p, s = ob[:, 2::4], ob[:, 3::4]
    occ = (p > 0) & (s > 0)
    return np.where(occ, p, 0), np.where(occ, s, 0)


def best_ask(orderbook):
    ob = np.asarray(orderbook, dtype=np.int64)
    p, s = ob[:, 0], ob[:, 1]
    return np.where((s > 0) & (p > 0) & (p < DUMMY_ASK), p, 0)


def sweep_curves(bid_p, bid_s, quantities=QUANTITIES):
    """Vectorised price-priority market sell of each q into each bid book.

    bid_p, bid_s: (n, L) raw prices / sizes, best first, 0 = empty level.
    Returns R (n, Q) revenue in dollars, F (n, Q) filled shares, levels (n, Q) levels touched.
    """
    p, s = np.asarray(bid_p, np.int64), np.asarray(bid_s, np.int64)
    before = np.cumsum(s, axis=1) - s                              # shares ahead of each level
    q = np.asarray(quantities, np.int64)[None, :, None]
    take = np.clip(q - before[:, None, :], 0, s[:, None, :])        # (n, Q, L)
    F = take.sum(axis=2)
    R = (take * p[:, None, :]).sum(axis=2) / PRICE_SCALE            # exact integer sum, then $
    return R, F, (take > 0).sum(axis=2)


def grid_index(times, grid):
    """Index of the last row with time <= each grid time (-1 if none)."""
    return np.searchsorted(np.asarray(times, float), np.asarray(grid, float), side="right") - 1


# -- one-second curves -----------------------------------------------------------------------
def build_curves(times, orderbook, first=SESSION[0] + 1, last=SESSION[1], step=1,
                 quantities=QUANTITIES, depth_levels=DEPTH_LEVELS):
    """One row per grid second: book summary plus R(q), F(q) for each q (compact, wide)."""
    times = np.asarray(times, float)
    grid = np.arange(first, last + 1, step, dtype=np.int64)
    idx = grid_index(times, grid)
    if (idx < 0).any():
        raise ValueError("grid starts before the first snapshot")
    ob = np.asarray(orderbook, np.int64)[idx]
    bp, bs = bid_arrays(ob)
    ap = best_ask(ob)
    bid, ask = bp[:, 0], ap
    two_sided = (bid > 0) & (ask > 0)
    out = {
        "t": grid,
        "snap_age": grid - times[idx],
        "best_bid": np.where(bid > 0, bid / PRICE_SCALE, np.nan),
        "best_ask": np.where(ask > 0, ask / PRICE_SCALE, np.nan),
        "mid": np.where(two_sided, (bid + ask) / (2 * PRICE_SCALE), np.nan),
        "crossed": two_sided & (bid >= ask),
        "n_bid_levels": (bs > 0).sum(axis=1).astype(np.int8),
    }
    cs, cn = np.cumsum(bs, axis=1), np.cumsum(bs * bp, axis=1) / PRICE_SCALE
    for L in depth_levels:
        out[f"depth_{L}"] = cs[:, L - 1].astype(np.int32)
        out[f"notional_{L}"] = cn[:, L - 1]
    R, F, lv = sweep_curves(bp, bs, quantities)
    for k, q in enumerate(quantities):
        out[f"R_{q}"] = R[:, k]
        out[f"F_{q}"] = F[:, k].astype(np.int32)
        out[f"levels_{q}"] = lv[:, k].astype(np.int8)
    return pd.DataFrame(out)


def quantities_of(curves):
    return tuple(int(c[2:]) for c in curves.columns if c.startswith("R_"))


def execution_metrics(curves, q):
    """Immediate-execution metrics for one q: filled, full, avg price, cost bps, beyond best."""
    R, F, mid = curves[f"R_{q}"].to_numpy(), curves[f"F_{q}"].to_numpy(), curves["mid"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(F > 0, R / F, np.nan)
        cost = np.where(F > 0, (mid * F - R) / (mid * F) * 1e4, np.nan)
    return pd.DataFrame({"F": F, "full": F == q, "avg_price": avg, "cost_bps": cost,
                         "beyond_best": curves[f"levels_{q}"].to_numpy() > 1}, index=curves.index)


# -- future alignment and targets ---------------------------------------------------------------
def future_index(t, h):
    """Row j with t[j] == t[i] + h exactly (same day frame), else -1."""
    t = np.asarray(t)
    j = np.searchsorted(t, t + h)
    j_ok = np.minimum(j, len(t) - 1)
    return np.where((j < len(t)) & (t[j_ok] == t + h), j_ok, -1)


def _take(a, j):
    a = np.asarray(a, float)
    return np.where(j >= 0, a[np.maximum(j, 0)], np.nan)


def make_targets(curves, h, quantities=None, depth_levels=DEPTH_LEVELS):
    """Wide target frame for ONE day and ONE horizon h (seconds); NaN where t + h is missing.

    Price:      dmid, dmid_bps, dbid, dbid_bps (future minus current).
    Liquidity:  f_depth_L, f_notional_L.
    Execution:  per q: f_R, f_F, f_full, f_avg, f_cost_bps (vs mid at t+h),
                f_cost_rel_t_bps (vs mid at t) = price_part_bps + f_liq_part_bps.
    """
    if "date" in curves and curves["date"].nunique() > 1:
        raise ValueError("make_targets works on one trading day at a time")
    quantities = quantities or quantities_of(curves)
    j = future_index(curves["t"].to_numpy(), h)
    mid, bid = curves["mid"].to_numpy(), curves["best_bid"].to_numpy()
    fmid, fbid = _take(mid, j), _take(bid, j)
    out = {
        "t": curves["t"].to_numpy(), "has_future": j >= 0,
        "dmid": fmid - mid, "dmid_bps": (fmid - mid) / mid * 1e4,
        "dbid": fbid - bid, "dbid_bps": (fbid - bid) / bid * 1e4,
        "price_part_bps": (mid - fmid) / mid * 1e4,
    }
    for L in depth_levels:
        out[f"f_depth_{L}"] = _take(curves[f"depth_{L}"], j)
        out[f"f_notional_{L}"] = _take(curves[f"notional_{L}"], j)
    with np.errstate(invalid="ignore", divide="ignore"):
        for q in quantities:
            fR, fF = _take(curves[f"R_{q}"], j), _take(curves[f"F_{q}"], j)
            ok = fF > 0
            favg = np.where(ok, fR / fF, np.nan)
            out[f"f_R_{q}"], out[f"f_F_{q}"] = fR, fF
            out[f"f_full_{q}"] = np.where(j >= 0, fF == q, np.nan)
            out[f"f_avg_{q}"] = favg
            out[f"f_cost_bps_{q}"] = np.where(ok, (1 - favg / fmid) * 1e4, np.nan)
            out[f"f_liq_part_bps_{q}"] = fmid / mid * out[f"f_cost_bps_{q}"]
            out[f"f_cost_rel_t_bps_{q}"] = np.where(ok, (1 - favg / mid) * 1e4, np.nan)
    return pd.DataFrame(out, index=curves.index)


def waiting_benefit_bps(curves, targets, q):
    """Per-share gain from selling at t + h instead of t, in bps of mid_t (positive = waiting
    better). NaN unless both the immediate and the delayed sale fill q completely."""
    now = execution_metrics(curves, q)
    both = now["full"].to_numpy() & (targets[f"f_full_{q}"].to_numpy() == 1)
    gain = (targets[f"f_avg_{q}"].to_numpy() - now["avg_price"].to_numpy()) / curves["mid"].to_numpy() * 1e4
    return np.where(both, gain, np.nan)


# -- processed storage -------------------------------------------------------------------------
def curves_path(date, root="data/processed/aapl_curves"):
    return Path(root) / f"AAPL_{date}_curves_1s.parquet"


def save_curves(curves, date, root="data/processed/aapl_curves"):
    path = curves_path(date, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    curves.to_parquet(path, compression="zstd", index=False)
    return path


def load_curves(date, root="data/processed/aapl_curves"):
    return pd.read_parquet(curves_path(date, root))
