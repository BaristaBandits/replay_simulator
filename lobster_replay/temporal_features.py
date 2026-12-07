"""Causal temporal order-book features on the one-second grid (one trading day at a time).

Every function here takes arrays whose rows are CONSECUTIVE seconds of ONE trading day
(row i = the book at second t0 + i, i.e. the last book at or before that second). The value
at row i uses rows i - MAX_LOOKBACK .. i only, so features are causal; rows without enough
history are NaN, and history is never built across days (each day is computed on its own).

The same functions serve training (a whole day's grid) and live prediction (a short history
of the last MAX_LOOKBACK + 1 seconds, see ``temporal_forecaster.BookHistory``): a feature at
the last row of a 31-second history equals the training feature at that second.

Groups
------
1. price:      best-bid and mid changes over LAGS (bps)
2. depth:      changes in cumulative bid / ask depth at DEPTH_LEVELS over LAGS (shares)
3. cost:       change in the current execution cost of the requested q over COST_LAGS (bps;
               request-dependent, returned separately as an (n, Q, len(COST_LAGS)) array)
4. imbalance:  changes in depth imbalance at DEPTH_LEVELS and in microprice over LAGS
5. variability: realised mid and best-bid volatility, std of depths over WINDOWS
6. events:     per-second counts / volumes of additions, cancellations and executions by
               side and best-level order-flow imbalance (OFI), summed over EVENT_WINDOWS.
               Built from the LOBSTER-format message file, which (10-level rule) contains
               only messages that change the visible 10-level book, plus hidden executions.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as FE
from . import targets as T

LAGS = (1, 2, 5, 10, 30)
COST_LAGS = (1, 2, 5, 10)
WINDOWS = (5, 10, 30)
EVENT_WINDOWS = (1, 5, 10, 30)
DEPTH_LEVELS = FE.DEPTH_LEVELS
MAX_LOOKBACK = 30
EVENT_ROOT = "data/processed/aapl_events_1s"
EVENT_COLUMNS = ["add_n_bid", "add_n_ask", "add_vol_bid", "add_vol_ask",
                 "cancel_n_bid", "cancel_n_ask", "cancel_vol_bid", "cancel_vol_ask",
                 "exec_n_bid", "exec_n_ask", "exec_vol_bid", "exec_vol_ask", "ofi"]


# -- small causal helpers (row i uses rows <= i) -------------------------------------------------
def _diff(x, L):
    out = np.full(x.shape, np.nan)
    out[L:] = x[L:] - x[:-L]
    return out


def _ret_bps(x, L):
    out = np.full(x.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[L:] = 1e4 * (x[L:] / x[:-L] - 1)
    return out


def _windows(x, W):
    """(n - W + 1, W) view of the last W values ending at each row >= W - 1."""
    return np.lib.stride_tricks.sliding_window_view(x, W)


def _rolling_rms(x, W):
    out = np.full(x.shape, np.nan)
    if len(x) >= W:
        out[W - 1:] = np.sqrt(np.mean(_windows(x, W) ** 2, axis=1))
    return out


def _rolling_std(x, W):
    out = np.full(x.shape, np.nan)
    if len(x) >= W:
        out[W - 1:] = np.std(_windows(x, W), axis=1)
    return out


def _rolling_sum(x, W):
    out = np.full(x.shape, np.nan)
    if len(x) >= W:
        out[W - 1:] = np.sum(_windows(x, W), axis=1)
    return out


# -- book-history features -----------------------------------------------------------------------
def book_history_features(bp, bs, ap, as_, quantities):
    """Groups 1-5 from (n, L) dollar/share arrays of consecutive seconds of one day.

    Returns (X (n, k) float32, names, dcost (n, Q, len(COST_LAGS)) float32, dcost_names)."""
    bp, bs, ap, as_ = (np.asarray(a, float) for a in (bp, bs, ap, as_))
    with np.errstate(invalid="ignore", divide="ignore"):
        bid, ask = bp[:, 0], ap[:, 0]
        mid = (bid + ask) / 2
        micro = (ask * bs[:, 0] + bid * as_[:, 0]) / (bs[:, 0] + as_[:, 0])
        cb, ca = np.cumsum(bs, axis=1), np.cumsum(as_, axis=1)
        depth = {}
        for L in DEPTH_LEVELS:
            depth[f"bid_depth_{L}"], depth[f"ask_depth_{L}"] = cb[:, L - 1], ca[:, L - 1]
        imb = {L: (cb[:, L - 1] - ca[:, L - 1]) / (cb[:, L - 1] + ca[:, L - 1]) for L in DEPTH_LEVELS}
        cols = {}
        for L in LAGS:                                                    # 1. price changes
            cols[f"dbid_bps_{L}s"] = _ret_bps(bid, L)
            cols[f"dmid_bps_{L}s"] = _ret_bps(mid, L)
        for name, x in depth.items():                                     # 2. depth changes
            for L in LAGS:
                cols[f"d{name}_{L}s"] = _diff(x, L)
        for lev, x in imb.items():                                        # 4. imbalance / microprice
            for L in LAGS:
                cols[f"dimbalance_{lev}_{L}s"] = _diff(x, L)
        for L in LAGS:
            cols[f"dmicro_bps_{L}s"] = _ret_bps(micro, L)
        r_mid, r_bid = _ret_bps(mid, 1), _ret_bps(bid, 1)                 # 5. variability
        for W in WINDOWS:
            cols[f"vol_mid_bps_{W}s"] = _rolling_rms(r_mid, W)
            cols[f"vol_bid_bps_{W}s"] = _rolling_rms(r_bid, W)
            for name in ("bid_depth_1", "bid_depth_5", "bid_depth_10", "ask_depth_1", "ask_depth_5",
                         "ask_depth_10"):
                cols[f"std_{name}_{W}s"] = _rolling_std(depth[name], W)
        cost = FE.current_cost_bps(bp, bs, quantities)                    # 3. cost changes, (n, Q)
        dcost = np.stack([_diff(cost, L) for L in COST_LAGS], axis=2)
    names = list(cols)
    X = np.column_stack([cols[n] for n in names]).astype(np.float32)
    return X, names, dcost.astype(np.float32), [f"dcost_bps_{L}s" for L in COST_LAGS]


# -- event (message-level) features ----------------------------------------------------------------
def event_seconds(times, types, sizes, directions, top_rows, grid):
    """Per-second aggregates (len(grid), len(EVENT_COLUMNS)) from one day's messages.

    A message at time tau is counted in grid second ceil(tau): exactly the messages already
    reflected in the book at that second (last book at or before t). top_rows are the
    level-1 orderbook columns (ask_p, ask_s, bid_p, bid_s) after each message, used for OFI.
    Directions follow LOBSTER: 1 = resting buy order (bid side), -1 = resting sell (ask side);
    an execution on the bid side is a sell market order."""
    grid = np.asarray(grid, np.int64)
    s = np.clip(np.ceil(np.asarray(times, float)).astype(np.int64), grid[0], grid[-1]) - grid[0]
    types, sizes, d = np.asarray(types), np.asarray(sizes, float), np.asarray(directions)
    n = len(grid)
    out = {}
    for kind, sel in (("add", types == 1), ("cancel", (types == 2) | (types == 3)),
                      ("exec", (types == 4) | (types == 5))):
        for side, dv in (("bid", 1), ("ask", -1)):
            m = sel & (d == dv)
            out[f"{kind}_n_{side}"] = np.bincount(s[m], minlength=n)
            out[f"{kind}_vol_{side}"] = np.bincount(s[m], weights=sizes[m], minlength=n)
    top = np.asarray(top_rows, float)
    ap, as_, bp, bs = top[:, 0], top[:, 1], top[:, 2], top[:, 3]
    e = np.zeros(len(top))
    bterm = np.where(bp[1:] > bp[:-1], bs[1:], np.where(bp[1:] == bp[:-1], bs[1:] - bs[:-1], -bs[:-1]))
    aterm = np.where(ap[1:] < ap[:-1], as_[1:], np.where(ap[1:] == ap[:-1], as_[1:] - as_[:-1], -as_[:-1]))
    e[1:] = bterm - aterm
    out["ofi"] = np.bincount(s, weights=e, minlength=n)
    return np.column_stack([out[c] for c in EVENT_COLUMNS]).astype(np.float64)


def event_window_features(ev):
    """Group 6: rolling sums of the per-second aggregates over EVENT_WINDOWS, plus the
    signed trade imbalance (buyer- minus seller-initiated volume over total, 0 if no trades)."""
    ev = np.asarray(ev, float)
    cols = {}
    for W in EVENT_WINDOWS:
        sums = np.column_stack([_rolling_sum(ev[:, k], W) for k in range(ev.shape[1])])
        for k, c in enumerate(EVENT_COLUMNS):
            cols[f"{c}_{W}s"] = sums[:, k]
        buy, sell = sums[:, EVENT_COLUMNS.index("exec_vol_ask")], sums[:, EVENT_COLUMNS.index("exec_vol_bid")]
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[f"trade_imbalance_{W}s"] = np.where(buy + sell > 0, (buy - sell) / (buy + sell), 0.0)
            cols[f"trade_imbalance_{W}s"][np.isnan(buy)] = np.nan
    names = list(cols)
    return np.column_stack([cols[n] for n in names]).astype(np.float32), names


# -- per-day cache of event aggregates ------------------------------------------------------------
def event_path(date, root=EVENT_ROOT):
    return Path(root) / f"AAPL_{date}_events_1s.parquet"


def build_event_seconds(date, root=EVENT_ROOT, raw_root="data/raw/itch/aapl"):
    """Stream one day's raw files with only the needed columns; write a ~0.3 MB Parquet."""
    mpath, opath = T.day_paths(date, raw_root)
    msg = pd.read_csv(mpath, header=None, usecols=[0, 1, 3, 5], names=["time", "type", "size", "direction"],
                      dtype={"time": float, "type": np.int8, "size": np.int64, "direction": np.int8})
    top = pd.read_csv(opath, header=None, usecols=[0, 1, 2, 3], dtype=np.int64).to_numpy()
    if len(top) != len(msg):
        raise ValueError("message and orderbook files differ in length")
    grid = np.arange(T.SESSION[0] + 1, T.SESSION[1] + 1, dtype=np.int64)
    ev = event_seconds(msg["time"].to_numpy(), msg["type"].to_numpy(), msg["size"].to_numpy(),
                       msg["direction"].to_numpy(), top, grid)
    df = pd.DataFrame(ev, columns=EVENT_COLUMNS)
    df.insert(0, "t", grid)
    path = event_path(date, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    return path, {"messages": int(len(msg)), "types": msg["type"].value_counts().sort_index().to_dict()}


def load_event_seconds(date, root=EVENT_ROOT):
    df = pd.read_parquet(event_path(date, root))
    return df["t"].to_numpy(), df[EVENT_COLUMNS].to_numpy(float)
