"""Joint execution-proceeds forecaster: predict R_{t+h}(q) from the book observed at t.

Target (normalised, bps):   y = 1e4 * (R_{t+h}(q) / (q * bid_t) - 1)
Proceeds from a prediction: R_hat = q * bid_t * (1 + y_hat / 1e4)

Only fully fillable future sales (F_{t+h}(q) = q) are labelled; partial fills are excluded
and counted, never treated as complete.

Data layout (no 150x duplication): one ``DayData`` per trading day holds per-second snapshot
features (n, k) and per-(h, q) labels (H, n, Q). Training rows are gathered on the fly from
(snapshot, h, q) index triples by ``assemble``.

Interfaces (dollar proceeds, current book only; no strategy, inventory, rho or future data):
    forecaster.predict(book, horizon, quantity) -> float
    forecaster.predict_matrix(book, horizons, quantities) -> (len(horizons), len(quantities))
``book`` is a simulator Observation, a book.OrderBook or a raw LOBSTER orderbook row.
Quantities between grid points are linearly interpolated in dollars (0 shares -> $0);
quantities above the trained grid and horizons outside it raise ValueError.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as FE
from . import targets as T

HORIZONS = tuple(range(1, 11))
QUANTITIES = tuple(range(100, 1501, 100))
BOOK_ROOT = "data/processed/aapl_book_1s"


# -- per-second book snapshots ----------------------------------------------------------------------
def book_path(date, root=BOOK_ROOT):
    return Path(root) / f"AAPL_{date}_book_1s.parquet"


def build_book_snapshots(date, root=BOOK_ROOT, raw_root="data/raw/itch/aapl"):
    """Raw 40-column book at each grid second (last row at or before t), compact Parquet."""
    d = T.load_day(date, raw_root)
    grid = np.arange(T.SESSION[0] + 1, T.SESSION[1] + 1, dtype=np.int64)
    idx = T.grid_index(d.times, grid)
    ob = d.orderbook.to_numpy(np.int64)[idx]
    df = pd.DataFrame(ob, columns=[f"c{i}" for i in range(ob.shape[1])])
    df.insert(0, "t", grid)
    path = book_path(date, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    return path


def load_book_snapshots(date, root=BOOK_ROOT):
    df = pd.read_parquet(book_path(date, root))
    return df["t"].to_numpy(), df.drop(columns="t").to_numpy(np.int64)


# -- labelled day ---------------------------------------------------------------------------------
@dataclass
class DayData:
    date: str
    t: np.ndarray            # (n,) decision seconds
    X: np.ndarray            # (n, k) float32 snapshot features
    names: list
    bid: np.ndarray          # (n,) best bid at t, $
    cur_cost: np.ndarray     # (n, Q) persistence forecast of y (NaN if q not fillable now)
    R_now: np.ndarray        # (n, Q) proceeds selling now, $
    y: np.ndarray            # (H, n, Q) normalised target (NaN if not labelled)
    fut_full: np.ndarray     # (H, n, Q) future sale fully fillable
    has_future: np.ndarray   # (H, n) row t + h exists in the same day
    horizons: tuple = HORIZONS
    quantities: tuple = QUANTITIES
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.t)


def make_day(date, window=T.ANALYSIS_WINDOW, horizons=HORIZONS, quantities=QUANTITIES,
             book_root=BOOK_ROOT, curves_root="data/processed/aapl_curves"):
    """Features at t from the book snapshot at t; labels from the Phase-1 curves at exactly t + h."""
    t_all, rows = load_book_snapshots(date, book_root)
    curves = T.load_curves(date, curves_root)
    if not np.array_equal(curves["t"].to_numpy(), t_all):
        raise ValueError("book snapshots and curves are on different grids")
    keep = (t_all >= window[0]) & (t_all <= window[1])
    bp, bs, ap, as_ = FE.arrays_from_rows(rows[keep])
    X, names = FE.book_features(bp, bs, ap, as_)
    bid = bp[:, 0]
    R_now, F_now = FE.sweep(bp, bs, quantities)
    cur = FE.current_cost_bps(bp, bs, quantities).astype(np.float32)
    H, n, Q = len(horizons), int(keep.sum()), len(quantities)
    y = np.full((H, n, Q), np.nan)                      # float64: dollar curves are rebuilt from it
    fut_full = np.zeros((H, n, Q), bool)
    has = np.zeros((H, n), bool)
    pos = np.flatnonzero(keep)
    qa = np.asarray(quantities, float)
    Rq = curves[[f"R_{q}" for q in quantities]].to_numpy()
    Fq = curves[[f"F_{q}" for q in quantities]].to_numpy()
    for a, h in enumerate(horizons):
        j = T.future_index(t_all, h)[pos]                     # same-day row at exactly t + h
        ok = j >= 0
        has[a] = ok
        jj = np.maximum(j, 0)
        full = ok[:, None] & (Fq[jj] == qa[None, :])
        fut_full[a] = full
        y[a] = np.where(full, 1e4 * (Rq[jj] / (qa[None, :] * bid[:, None]) - 1), np.nan)
    return DayData(date, t_all[keep], X, names, bid, cur, R_now, y, fut_full, has, tuple(horizons),
                   tuple(quantities), {"window": window})


def exclusion_table(day):
    """Per (h, q): labelled examples and the fraction excluded because the future sale is partial."""
    rows = []
    for a, h in enumerate(day.horizons):
        has = day.has_future[a]
        for b, q in enumerate(day.quantities):
            ff = day.fut_full[a][has, b]
            rows.append({"date": day.date, "h": h, "q": q, "n_with_future": int(has.sum()),
                         "n_labelled": int(ff.sum()), "frac_partial_future": float(1 - ff.mean()),
                         "frac_partial_now": float(np.isnan(day.cur_cost[has, b]).mean())})
    return pd.DataFrame(rows)


def assemble(day, i, a, b):
    """Design matrix and target for index triples (snapshot i, horizon idx a, quantity idx b).
    Column -3 is ``current_cost_bps``, the persistence forecast, used as the boosting base."""
    h = np.asarray(day.horizons, np.float32)[a]
    q = np.asarray(day.quantities, np.float32)[b]
    X = np.column_stack([day.X[i], day.cur_cost[i, b], h, q]).astype(np.float32)
    return X, day.y[a, i, b]


def sample_triples(day, per_snapshot, seed):
    """Up to `per_snapshot` distinct (h, q) pairs per snapshot, uniformly at random, then keep
    labelled ones. per_snapshot=None keeps every pair."""
    H, Q = len(day.horizons), len(day.quantities)
    rng = np.random.default_rng(seed)
    if per_snapshot is None or per_snapshot >= H * Q:
        i, k = np.divmod(np.arange(day.n * H * Q), H * Q)
    else:
        k = np.argsort(rng.random((day.n, H * Q)), axis=1)[:, :per_snapshot].ravel()
        i = np.repeat(np.arange(day.n), per_snapshot)
    a, b = np.divmod(k, Q)
    ok = day.fut_full[a, i, b] & np.isfinite(day.cur_cost[i, b])     # labelled and fillable now
    return i[ok], a[ok], b[ok]


# -- prediction interface -------------------------------------------------------------------------------
def _check_request(horizons, quantities, grid_h, grid_q):
    hs = np.atleast_1d(np.asarray(horizons, float))
    qs = np.atleast_1d(np.asarray(quantities, float))
    if np.any(~np.isin(hs, grid_h)):
        raise ValueError(f"horizons must be in the trained grid {tuple(grid_h)}; got {hs.tolist()}")
    if np.any(qs < 0) or np.any(qs > max(grid_q)):
        raise ValueError(f"quantities must be in [0, {max(grid_q)}]; got {qs.tolist()}")
    return hs, qs


def interpolate_proceeds(grid_q, grid_values, quantities):
    """Linear interpolation in dollars over the grid with the anchor (0, $0). grid_values (H, Qg)."""
    xq = np.concatenate([[0.0], np.asarray(grid_q, float)])
    out = np.empty((grid_values.shape[0], len(quantities)))
    for r in range(grid_values.shape[0]):
        out[r] = np.interp(quantities, xq, np.concatenate([[0.0], grid_values[r]]))
    return out


class _Interface:
    horizons = HORIZONS
    quantities = QUANTITIES

    def _grid_dollars(self, book, hs):                     # (len(hs), Qg) dollars
        raise NotImplementedError

    def predict_matrix(self, book, horizons, quantities):
        hs, qs = _check_request(horizons, quantities, self.horizons, self.quantities)
        return interpolate_proceeds(self.quantities, self._grid_dollars(book, hs), qs)

    def predict(self, book, horizon, quantity):
        return float(self.predict_matrix(book, [horizon], [quantity])[0, 0])


class PersistenceForecaster(_Interface):
    """The future book equals the current book: R_{t+h}(q) = R_t(q) for every h."""

    def predict_norm(self, cur_cost, X=None):
        return cur_cost

    def _grid_dollars(self, book, hs):
        bp, bs, _, _ = FE.arrays_from_book(book)
        R, _ = FE.sweep(bp, bs, self.quantities)
        return np.repeat(R, len(hs), axis=0)


class LGBMProceedsForecaster(_Interface):
    """LightGBM on the normalised target. With config["residual"] (default) the trees model
    y - current_cost_bps: boosting starts from persistence (LightGBM init_score), so the
    prediction is current_cost_bps + booster output. Quantities the current book cannot fill
    have no persistence base and are returned as NaN."""

    def __init__(self, booster, config):
        self.booster, self.config = booster, config
        self.horizons = tuple(config["horizons"])
        self.quantities = tuple(config["quantities"])
        self.feature_names = list(config["feature_names"])

    def predict_norm(self, X):
        out = self.booster.predict(X, num_threads=self.config.get("predict_threads", 1))
        if self.config.get("residual", True):
            out = out + X[:, self.feature_names.index("current_cost_bps")]
        return out

    def _grid_dollars(self, book, hs):
        bp, bs, ap, as_ = FE.arrays_from_book(book)
        if not np.isfinite(bp[0, 0]):
            raise ValueError("book has no bid")
        snap, names = FE.book_features(bp, bs, ap, as_)
        if names != self.feature_names[:len(names)]:
            raise ValueError("feature layout differs from the trained model")
        cur = FE.current_cost_bps(bp, bs, self.quantities)[0]
        H, Q = len(hs), len(self.quantities)
        X = np.empty((H * Q, snap.shape[1] + 3), np.float32)
        X[:, :snap.shape[1]] = snap[0]
        X[:, -3] = np.tile(cur, H)
        X[:, -2] = np.repeat(hs, Q)
        X[:, -1] = np.tile(self.quantities, H)
        y = self.predict_norm(X).reshape(H, Q)
        q = np.asarray(self.quantities, float)[None, :]
        return q * bp[0, 0] * (1 + y / 1e4)

    def save(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "model.txt"))
        (d / "config.json").write_text(json.dumps(self.config, indent=1))
        return d

    @classmethod
    def load(cls, directory):
        import lightgbm as lgb
        d = Path(directory)
        return cls(lgb.Booster(model_file=str(d / "model.txt")), json.loads((d / "config.json").read_text()))
