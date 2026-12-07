"""Liquidity-only forecaster: depth-consumption cost at t + h, relative to the best bid at t + h.

    depth_cost_t(q) = 1e4 * (1 - R_t(q) / (q * best_bid_t))      >= 0, spread excluded
    target          = depth_cost_{t+h}(q), using the book and best bid AT t + h   (labels only)
    prediction      = max(0, depth_cost_t(q) + correction(features at t))         (persistence base)
    proceeds        = q * best_bid_t * (1 - prediction / 1e4)                     (best bid held at t)

The future best bid is used only to build labels; nothing at t + h is ever an input feature.
Trained only on fully fillable future sales. Quantities the CURRENT book cannot fill have no
persistence base: their predictions (and the interpolated dollars that depend on them) are NaN,
never zero.

Reuses the existing feature code (snapshot, temporal, event blocks), the row sampler, the
ridge/LightGBM backends and the live ``BookHistory`` of ``temporal_forecaster``. ``LiqDay`` is
shaped like ``TemporalDay`` so ``temporal_forecaster.assemble`` and ``proceeds_forecaster``'s
sampler work on it unchanged.
"""
from dataclasses import dataclass, field

import numpy as np

from . import features as FE
from . import proceeds_forecaster as PF
from . import targets as T
from . import temporal_features as TF
from . import temporal_forecaster as TFC

HORIZONS = PF.HORIZONS
SMALL_QUANTITIES = (50, 75, 80, 90, 125, 150)
QUANTITIES = tuple(sorted(set(PF.QUANTITIES) | set(SMALL_QUANTITIES)))      # 21 sizes
JOINT_IDX = [QUANTITIES.index(q) for q in PF.QUANTITIES]                       # the joint models' grid
REQUEST_FEATURES = ["current_depth_cost_bps", "horizon", "quantity"]
DCOST_NAMES = [f"ddepth_cost_bps_{L}s" for L in TF.COST_LAGS]
TOL = 1e-9


# -- depth cost ------------------------------------------------------------------------------------
def depth_cost_bps(bid_p, bid_s, quantities):
    """(depth cost in bps, proceeds $, fully-fillable mask), each (n, Q). NaN cost where q is not
    fully fillable. Zero exactly when q fits in the best bid."""
    R, F = FE.sweep(bid_p, bid_s, quantities)
    q = np.asarray(quantities, float)[None, :]
    bid = np.asarray(bid_p, float)[:, :1]
    full = F >= q - TOL
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = np.where(full, 1e4 * (1 - R / (q * bid)), np.nan)
    return cost, R, full


# -- labelled day ---------------------------------------------------------------------------------
@dataclass
class LiqDay:
    date: str
    t: np.ndarray
    X: np.ndarray             # (n, k) snapshot features at t
    names_s: list
    Xt: np.ndarray            # (n, kt) temporal features at t
    names_t: list
    dcost: np.ndarray         # (n, Q, 4) change in the depth cost of each grid q at t
    names_dcost: list
    Xe: np.ndarray            # (n, ke) event features (None if not built)
    names_e: list
    bid: np.ndarray           # (n,) best bid at t
    cur_cost: np.ndarray      # (n, Q) depth cost now = the persistence forecast (NaN if q not fillable now)
    R_now: np.ndarray         # (n, Q) proceeds selling now
    y: np.ndarray             # (H, n, Q) target: depth cost at t + h, vs the best bid at t + h (NaN if unlabelled)
    R_fut: np.ndarray         # (H, n, Q) realised proceeds at t + h (evaluation only; NaN if unlabelled)
    fut_full: np.ndarray      # (H, n, Q) the future sale is fully fillable
    has_future: np.ndarray    # (H, n)
    bid_fut: np.ndarray       # (H, n) best bid at t + h (evaluation / diagnostics only, never a feature)
    horizons: tuple = HORIZONS
    quantities: tuple = QUANTITIES
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.t)

    @property
    def base(self):                           # lets temporal_forecaster.assemble run on this day
        return self

    def names(self, blocks):
        m = {"snapshot": self.names_s, "temporal": self.names_t, "dcost": self.names_dcost, "event": self.names_e}
        return [n for b in blocks for n in m[b]] + REQUEST_FEATURES


def make_liq_day(date, window=T.ANALYSIS_WINDOW, horizons=HORIZONS, quantities=QUANTITIES, with_events=True,
                 book_root=PF.BOOK_ROOT, event_root=TF.EVENT_ROOT):
    """Everything from the per-second book snapshots (+ event aggregates); one day at a time."""
    t_all, rows = PF.load_book_snapshots(date, book_root)
    if np.any(np.diff(t_all) != 1):
        raise ValueError("book snapshots must be consecutive seconds")
    bp, bs, ap, as_ = FE.arrays_from_rows(rows)
    cost_all, R_all, full_all = depth_cost_bps(bp, bs, quantities)
    keep = (t_all >= window[0]) & (t_all <= window[1])
    pos = np.flatnonzero(keep)
    k = lambda a: a[keep]
    X, names_s = FE.book_features(*(k(a) for a in (bp, bs, ap, as_)))
    Xt, names_t, dc, _ = TF.book_history_features(bp, bs, ap, as_, quantities)
    dcost = -k(dc)                                         # depth cost = -(proceeds cost): sign flipped
    Xe = names_e = None
    if with_events:
        te, ev = TF.load_event_seconds(date, event_root)
        if not np.array_equal(te, t_all):
            raise ValueError("event aggregates and book snapshots are on different grids")
        Xe, names_e = TF.event_window_features(ev)
        Xe = k(Xe)
    H, n, Q = len(horizons), len(pos), len(quantities)
    y = np.full((H, n, Q), np.nan)
    R_fut = np.full((H, n, Q), np.nan)
    fut_full = np.zeros((H, n, Q), bool)
    has = np.zeros((H, n), bool)
    bid_fut = np.full((H, n), np.nan)
    for a, h in enumerate(horizons):
        j = T.future_index(t_all, h)[pos]                  # same-day row at exactly t + h
        ok = j >= 0
        has[a] = ok
        jj = np.maximum(j, 0)
        bid_fut[a] = np.where(ok, bp[jj, 0], np.nan)
        full = ok[:, None] & full_all[jj]
        fut_full[a] = full
        y[a] = np.where(full, cost_all[jj], np.nan)        # best bid AT t + h enters here, labels only
        R_fut[a] = np.where(full, R_all[jj], np.nan)
    return LiqDay(date, t_all[keep], X, names_s, k(Xt), names_t, dcost.astype(np.float32), DCOST_NAMES, Xe, names_e,
                  bp[keep, 0], cost_all[keep].astype(np.float32), R_all[keep], y, R_fut, fut_full, has,
                  bid_fut, tuple(horizons), tuple(quantities), {"window": window})


# -- forecasters ------------------------------------------------------------------------------------
class LiquidityPersistence(PF.PersistenceForecaster):
    """Depth cost stays as it is: R_{t+h}(q) = R_t(q). NaN for grid sizes the book cannot fill."""
    quantities = QUANTITIES

    def _grid_dollars(self, book, hs):
        bp, bs, _, _ = FE.arrays_from_book(book)
        R, F = FE.sweep(bp, bs, self.quantities)
        R = np.where(F >= np.asarray(self.quantities, float)[None, :] - TOL, R, np.nan)
        return np.repeat(R, len(hs), axis=0)


class LiquidityForecaster(TFC.TemporalProceedsForecaster):
    """prediction = max(0, current depth cost + correction); dollars = q * best_bid_t * (1 - cost / 1e4).

    Snapshot-only models accept a single book (Observation, OrderBook, raw row) or a BookHistory;
    models with temporal or event blocks need a BookHistory (31 consecutive one-second books)."""

    def predict_norm(self, X):
        cost = self.backend.predict(X, num_threads=self.config.get("predict_threads", 1)) + X[:, -3]
        return np.maximum(cost, 0.0)                       # NaN (unfillable now) stays NaN

    def design(self, book, hs):
        snapshot_only = self.blocks == ("snapshot",)
        if isinstance(book, TFC.BookHistory):
            if not snapshot_only and len(book) < TF.MAX_LOOKBACK + 1:
                raise ValueError(f"need {TF.MAX_LOOKBACK + 1} consecutive seconds of history, have {len(book)}")
            bp, bs, ap, as_ = book.arrays()
        elif snapshot_only:
            bp, bs, ap, as_ = FE.arrays_from_book(book)
        else:
            raise TypeError("models with temporal or event features need a BookHistory")
        if not np.isfinite(bp[-1, 0]):
            raise ValueError("book has no bid")
        Q = len(self.quantities)
        per, names, hist = [], [], None
        for blk in self.blocks:
            if blk == "snapshot":
                x, n = FE.book_features(bp[-1:], bs[-1:], ap[-1:], as_[-1:])
                per.append(np.broadcast_to(x[0], (Q, x.shape[1])))
            elif blk in ("temporal", "dcost"):
                if hist is None:
                    hist = TF.book_history_features(bp, bs, ap, as_, self.quantities)
                Xt, nt, dc, _ = hist
                x, n = (np.broadcast_to(Xt[-1], (Q, Xt.shape[1])), nt) if blk == "temporal" else (-dc[-1], DCOST_NAMES)
                per.append(x)
            else:
                Xe, n = TF.event_window_features(book.event_matrix())
                per.append(np.broadcast_to(Xe[-1], (Q, Xe.shape[1])))
            names += n
        if names + REQUEST_FEATURES != self.feature_names:
            raise ValueError("feature layout differs from the trained model")
        cur = depth_cost_bps(bp[-1:], bs[-1:], self.quantities)[0][0]
        base = np.column_stack(per + [cur]).astype(np.float32)
        H = len(hs)
        X = np.empty((H * Q, base.shape[1] + 2), np.float32)
        X[:, :-2] = np.tile(base, (H, 1))
        X[:, -2] = np.repeat(hs, Q)
        X[:, -1] = np.tile(self.quantities, H)
        return X, bp[-1, 0]

    def _grid_dollars(self, book, hs):
        X, bid = self.design(book, hs)
        cost = self.predict_norm(X).reshape(len(hs), len(self.quantities))
        q = np.asarray(self.quantities, float)[None, :]
        return q * bid * (1 - cost / 1e4)
