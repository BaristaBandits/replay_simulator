"""Proceeds forecasters with temporal (history) and event features.

Same target, grid, normalisation and persistence base as ``proceeds_forecaster``:
    y = 1e4 * (R_{t+h}(q) / (q * bid_t) - 1),   prediction = current_cost_bps + correction
Models learn only the correction y - current_cost_bps (squared error).

Training data: ``TemporalDay`` = the Phase-2 ``DayData`` plus per-snapshot temporal features,
request-dependent cost changes (n, Q, 4) and event features, all computed once per snapshot
on that day's own grid. ``assemble`` gathers (snapshot, h, q) rows on the fly.

Live prediction needs history: ``BookHistory`` holds the last MAX_LOOKBACK + 1 one-second books
(and per-second event aggregates if the model uses them), and
    forecaster.predict_matrix(history, horizons, quantities) -> dollars
uses the newest book in the history as the current book. Features are computed by the same
functions as in training.
"""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import features as FE
from . import proceeds_forecaster as PF
from . import targets as T
from . import temporal_features as TF

BLOCKS = ("snapshot", "temporal", "dcost", "event")
FEATURE_SETS = {
    "temporal": ("temporal", "dcost"),                               # ridge
    "snap_temporal": ("snapshot", "temporal", "dcost"),
    "snap_temporal_event": ("snapshot", "temporal", "dcost", "event"),
}


@dataclass
class TemporalDay:
    base: PF.DayData
    Xt: np.ndarray           # (n, kt) temporal book features
    names_t: list
    dcost: np.ndarray        # (n, Q, len(COST_LAGS)) change in current cost of each grid q
    names_dcost: list
    Xe: np.ndarray           # (n, ke) event features (None if not built)
    names_e: list

    def __getattr__(self, k):                 # expose DayData fields (t, y, cur_cost, ...)
        return getattr(self.__dict__["base"], k)

    def names(self, blocks):
        m = {"snapshot": self.base.names, "temporal": self.names_t, "dcost": self.names_dcost,
             "event": self.names_e}
        return [n for b in blocks for n in m[b]] + FE.REQUEST_FEATURES


def make_temporal_day(date, window=T.ANALYSIS_WINDOW, with_events=True, book_root=PF.BOOK_ROOT,
                      curves_root="data/processed/aapl_curves", event_root=TF.EVENT_ROOT):
    base = PF.make_day(date, window, book_root=book_root, curves_root=curves_root)
    t_all, rows = PF.load_book_snapshots(date, book_root)
    if np.any(np.diff(t_all) != 1):
        raise ValueError("book snapshots must be consecutive seconds")
    keep = (t_all >= window[0]) & (t_all <= window[1])
    Xt, nt, dc, nd = TF.book_history_features(*FE.arrays_from_rows(rows), base.quantities)
    Xe = ne = None
    if with_events:
        te, ev = TF.load_event_seconds(date, event_root)
        if not np.array_equal(te, t_all):
            raise ValueError("event aggregates and book snapshots are on different grids")
        Xe, ne = TF.event_window_features(ev)
        Xe = Xe[keep]
    return TemporalDay(base, Xt[keep], nt, dc[keep], nd, Xe, ne)


def assemble(day, i, a, b, blocks):
    """Rows for index triples; column -3 is current_cost_bps (the persistence base)."""
    parts = []
    for blk in blocks:
        if blk == "snapshot":
            parts.append(day.base.X[i])
        elif blk == "temporal":
            parts.append(day.Xt[i])
        elif blk == "dcost":
            parts.append(day.dcost[i, b])
        elif blk == "event":
            parts.append(day.Xe[i])
    h = np.asarray(day.horizons, np.float32)[a]
    q = np.asarray(day.quantities, np.float32)[b]
    X = np.column_stack(parts + [day.cur_cost[i, b], h, q]).astype(np.float32)
    return X, day.y[a, i, b]


# -- live history ----------------------------------------------------------------------------------
class BookHistory:
    """The last MAX_LOOKBACK + 1 one-second books of ONE trading day, oldest first.

    push(t, book, events=None): t must be the next integer second (gaps raise; start a new
    BookHistory for a new day). ``book`` is anything ``features.arrays_from_book`` accepts,
    e.g. a simulator Observation (its simulated bid book). ``events`` is that second's row of
    per-second aggregates (``temporal_features.EVENT_COLUMNS``), needed only by event models."""

    def __init__(self, maxlen=TF.MAX_LOOKBACK + 1):
        self.maxlen = maxlen
        self.t, self.books, self.events = deque(maxlen=maxlen), deque(maxlen=maxlen), deque(maxlen=maxlen)

    def push(self, t, book, events=None):
        if float(t) != int(t):
            raise ValueError("history times must be integer seconds")
        t = int(t)
        if self.t and t != self.t[-1] + 1:
            raise ValueError(f"history must be consecutive seconds of one day: {self.t[-1]} -> {t}")
        self.t.append(t)
        self.books.append(FE.arrays_from_book(book))
        self.events.append(None if events is None else np.asarray(events, float))
        return self

    def __len__(self):
        return len(self.t)

    def arrays(self):
        return tuple(np.vstack([b[k] for b in self.books]) for k in range(4))

    def event_matrix(self):
        if any(e is None for e in self.events):
            raise ValueError("this model needs per-second event aggregates for every second of the history")
        return np.vstack(self.events)

    @classmethod
    def from_day(cls, date, t, with_events=False, book_root=PF.BOOK_ROOT, event_root=TF.EVENT_ROOT):
        """Seed a history with the recorded books (and events) of seconds t - 30 .. t."""
        t_all, rows = PF.load_book_snapshots(date, book_root)
        j = int(np.searchsorted(t_all, t))
        if j >= len(t_all) or t_all[j] != t or j < TF.MAX_LOOKBACK:
            raise ValueError("t must be a grid second with 30 s of same-day history")
        ev = TF.load_event_seconds(date, event_root)[1] if with_events else None
        h = cls()
        for k in range(j - TF.MAX_LOOKBACK, j + 1):
            h.push(t_all[k], rows[k], None if ev is None else ev[k])
        return h


# -- backends: predict the correction y - current_cost_bps ---------------------------------------------
class _LGBMBackend:
    kind = "lgbm"

    def __init__(self, booster):
        self.booster = booster

    def predict(self, X, num_threads=1):
        return self.booster.predict(X, num_threads=num_threads)

    def save(self, d):
        self.booster.save_model(str(d / "model.txt"))

    @classmethod
    def load(cls, d):
        import lightgbm as lgb
        return cls(lgb.Booster(model_file=str(d / "model.txt")))


class RidgeBackend:
    """One ridge regression per horizon on standardised features (NaN -> training mean)."""
    kind = "ridge"

    def __init__(self, mean, scale, coef, intercept, horizons, h_col=-2):
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.coef = {int(h): np.asarray(c, float) for h, c in coef.items()}
        self.intercept = {int(h): float(v) for h, v in intercept.items()}
        self.horizons, self.h_col = tuple(horizons), h_col

    def transform(self, X):
        Z = (np.asarray(X, float) - self.mean) / self.scale
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, X, num_threads=1):
        Z = self.transform(X)
        hcol = np.asarray(X)[:, self.h_col]
        out = np.zeros(len(Z))
        for h in self.horizons:
            m = hcol == h
            if m.any():
                out[m] = Z[m] @ self.coef[h] + self.intercept[h]
        return out

    @staticmethod
    def moments(X):
        X = np.asarray(X, float)
        mean = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        return np.nan_to_num(mean), np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)

    def save(self, d):
        (d / "ridge.json").write_text(json.dumps({
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "coef": {str(h): c.tolist() for h, c in self.coef.items()},
            "intercept": {str(h): v for h, v in self.intercept.items()},
            "horizons": list(self.horizons), "h_col": self.h_col}))

    @classmethod
    def load(cls, d):
        return cls(**json.loads((d / "ridge.json").read_text()))


def fit_ridge_stats(X, y, horizons, mean, scale, h_col=-2):
    """Sufficient statistics per horizon (Z'Z, Z'r, sums) for the correction r = y - cur."""
    stats = {}
    Z = (np.asarray(X, float) - mean) / scale
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    r = np.asarray(y, float) - np.asarray(X, float)[:, -3]
    for h in horizons:
        m = X[:, h_col] == h
        Zh, rh = Z[m], r[m]
        stats[h] = (Zh.T @ Zh, Zh.T @ rh, Zh.sum(0), rh.sum(), int(m.sum()))
    return stats


def solve_ridge(stats, alpha, mean, scale, horizons, h_col=-2):
    """Ridge with an unpenalised intercept; penalty alpha * n (alpha is per-observation)."""
    coef, icpt = {}, {}
    for h in horizons:
        ZZ, Zr, zs, rs, n = stats[h]
        zbar, rbar = zs / n, rs / n
        C = ZZ - n * np.outer(zbar, zbar)
        c = Zr - n * zbar * rbar
        beta = np.linalg.solve(C + alpha * n * np.eye(len(c)), c)
        coef[h], icpt[h] = beta, rbar - zbar @ beta
    return RidgeBackend(mean, scale, coef, icpt, horizons, h_col)


# -- forecaster --------------------------------------------------------------------------------------
class TemporalProceedsForecaster(PF._Interface):
    """prediction (bps) = current_cost_bps + backend correction; dollars = q * bid * (1 + y/1e4).
    ``predict_matrix(history, horizons, quantities)`` takes a ``BookHistory``."""

    def __init__(self, backend, config):
        self.backend, self.config = backend, config
        self.horizons = tuple(config["horizons"])
        self.quantities = tuple(config["quantities"])
        self.blocks = tuple(config["blocks"])
        self.feature_names = list(config["feature_names"])

    def predict_norm(self, X):
        corr = self.backend.predict(X, num_threads=self.config.get("predict_threads", 1))
        return corr + X[:, self.feature_names.index("current_cost_bps")]

    def design(self, history, hs):
        """(len(hs) * Q, k) feature rows for the newest book in ``history`` (h-major)."""
        if not isinstance(history, BookHistory):
            raise TypeError("temporal forecasters need a BookHistory, not a single book")
        if len(history) < TF.MAX_LOOKBACK + 1:
            raise ValueError(f"need {TF.MAX_LOOKBACK + 1} consecutive seconds of history, have {len(history)}")
        bp, bs, ap, as_ = history.arrays()
        if not np.isfinite(bp[-1, 0]):
            raise ValueError("book has no bid")
        Q = len(self.quantities)
        per_snap, names, hist = [], [], None
        for blk in self.blocks:
            if blk == "snapshot":
                x, n = FE.book_features(bp[-1:], bs[-1:], ap[-1:], as_[-1:])
                per_snap.append(np.broadcast_to(x[0], (Q, x.shape[1])))
            elif blk in ("temporal", "dcost"):
                if hist is None:
                    hist = TF.book_history_features(bp, bs, ap, as_, self.quantities)
                Xt, nt, dc, nd = hist
                x, n = (np.broadcast_to(Xt[-1], (Q, Xt.shape[1])), nt) if blk == "temporal" else (dc[-1], nd)
                per_snap.append(x)
            else:
                Xe, n = TF.event_window_features(history.event_matrix())
                per_snap.append(np.broadcast_to(Xe[-1], (Q, Xe.shape[1])))
            names += n
        if names + FE.REQUEST_FEATURES != self.feature_names:
            raise ValueError("feature layout differs from the trained model")
        cur = FE.current_cost_bps(bp[-1:], bs[-1:], self.quantities)[0]
        base = np.column_stack(per_snap + [cur]).astype(np.float32)            # (Q, k - 2)
        H = len(hs)
        X = np.empty((H * Q, base.shape[1] + 2), np.float32)
        X[:, :-2] = np.tile(base, (H, 1))
        X[:, -2] = np.repeat(hs, Q)
        X[:, -1] = np.tile(self.quantities, H)
        return X, bp[-1, 0]

    def _grid_dollars(self, history, hs):
        X, bid = self.design(history, hs)
        y = self.predict_norm(X).reshape(len(hs), len(self.quantities))
        q = np.asarray(self.quantities, float)[None, :]
        return q * bid * (1 + y / 1e4)

    def save(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.backend.save(d)
        (d / "config.json").write_text(json.dumps({**self.config, "backend": self.backend.kind}, indent=1))
        return d

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text())
        backend = {"lgbm": _LGBMBackend, "ridge": RidgeBackend}[cfg["backend"]].load(d)
        return cls(backend, cfg)


def lgbm_forecaster(booster, config):
    return TemporalProceedsForecaster(_LGBMBackend(booster), config)
