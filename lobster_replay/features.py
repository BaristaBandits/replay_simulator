"""Order-book features for forecasting, shared by training and live prediction.

Every feature is computed by ``book_features`` from dollar price and share arrays of shape
(n, L) (best level first, NaN price / 0 size for a missing level), so the same code serves:

* training, from raw LOBSTER rows (``arrays_from_rows``), and
* prediction, from a simulator ``Observation``, a ``book.OrderBook`` or a raw row
  (``arrays_from_book``). Simulated sizes may be fractional (rho > 0).

Prices enter only relative to the current best bid (bps), never as absolute dollars.
Features are produced by an ordered list of blocks (``SNAPSHOT_BLOCKS``); a block takes the
arrays and returns ``{name: (n,) array}``. Historical features can later be added as new
blocks without touching the existing ones.
"""
import numpy as np

from .book import PRICE_SCALE

LEVELS = 10
DEPTH_LEVELS = (1, 3, 5, 10)
DUMMY_ASK = 9_999_999_999


# -- input conversion ----------------------------------------------------------------------------
def arrays_from_rows(rows, levels=LEVELS):
    """Raw LOBSTER orderbook rows (n, 4L), int $x1e4 -> dollar/share arrays (n, L) each."""
    r = np.atleast_2d(np.asarray(rows, dtype=np.int64))
    ap, as_, bp, bs = r[:, 0::4], r[:, 1::4], r[:, 2::4], r[:, 3::4]
    a_ok = (as_ > 0) & (ap > 0) & (ap < DUMMY_ASK)
    b_ok = (bs > 0) & (bp > 0)
    return (np.where(b_ok, bp / PRICE_SCALE, np.nan)[:, :levels], np.where(b_ok, bs, 0).astype(float)[:, :levels],
            np.where(a_ok, ap / PRICE_SCALE, np.nan)[:, :levels], np.where(a_ok, as_, 0).astype(float)[:, :levels])


def _pad(x, fill, levels):
    x = np.asarray(x, float).ravel()[:levels]
    return np.concatenate([x, np.full(levels - len(x), fill)])


def arrays_from_book(book, levels=LEVELS):
    """One book -> (1, L) arrays. Accepts an object with bid_prices / bid_sizes / ask_prices /
    ask_sizes in dollars (simulator Observation, book.OrderBook) or a raw LOBSTER row."""
    if hasattr(book, "bid_prices"):
        bp, bs = np.asarray(book.bid_prices, float), np.asarray(book.bid_sizes, float)
        ap, as_ = np.asarray(book.ask_prices, float), np.asarray(book.ask_sizes, float)
        bk, ak = (bs > 0) & np.isfinite(bp), (as_ > 0) & np.isfinite(ap)
        bp, bs, ap, as_ = bp[bk], bs[bk], ap[ak], as_[ak]
        if np.any(np.diff(bp) > 0) or np.any(np.diff(ap) < 0):
            raise ValueError("book levels must be best first (bids descending, asks ascending)")
        return tuple(a[None, :] for a in (_pad(bp, np.nan, levels), _pad(bs, 0, levels),
                                          _pad(ap, np.nan, levels), _pad(as_, 0, levels)))
    return arrays_from_rows(np.asarray(book)[None, :], levels)


# -- execution against the current book -------------------------------------------------------------
def sweep(bid_p, bid_s, quantities):
    """Proceeds ($) and filled shares from selling each q into each bid book: (n, Q) each."""
    p = np.nan_to_num(np.asarray(bid_p, float))
    s = np.asarray(bid_s, float)
    before = np.cumsum(s, axis=1) - s
    q = np.asarray(quantities, float)[None, :, None]
    take = np.clip(q - before[:, None, :], 0, s[:, None, :])
    return (take * p[:, None, :]).sum(axis=2), take.sum(axis=2)


def current_cost_bps(bid_p, bid_s, quantities, tol=1e-9):
    """1e4 * (R_t(q) / (q * best_bid) - 1) for the current book; NaN if q is not fully fillable.
    This equals the persistence forecast of the normalised target."""
    R, F = sweep(bid_p, bid_s, quantities)
    q = np.asarray(quantities, float)[None, :]
    bid = np.asarray(bid_p, float)[:, :1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(F >= q - tol, 1e4 * (R / (q * bid) - 1), np.nan)


# -- feature blocks -------------------------------------------------------------------------------
def _levels(bp, bs, ap, as_):
    bid = bp[:, :1]
    out = {}
    for i in range(bp.shape[1]):
        out[f"bid_px_bps_{i + 1}"] = 1e4 * (bp[:, i] / bid[:, 0] - 1)
        out[f"ask_px_bps_{i + 1}"] = 1e4 * (ap[:, i] / bid[:, 0] - 1)
        out[f"bid_vol_{i + 1}"] = bs[:, i]
        out[f"ask_vol_{i + 1}"] = as_[:, i]
    return out


def _spread(bp, bs, ap, as_):
    return {"spread_bps": 1e4 * (ap[:, 0] / bp[:, 0] - 1), "spread_cents": 100 * (ap[:, 0] - bp[:, 0])}


def _depth_imbalance(bp, bs, ap, as_):
    cb, ca = np.cumsum(bs, axis=1), np.cumsum(as_, axis=1)
    out = {}
    for L in DEPTH_LEVELS:
        b, a = cb[:, L - 1], ca[:, L - 1]
        out[f"bid_depth_{L}"], out[f"ask_depth_{L}"] = b, a
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"imbalance_{L}"] = (b - a) / (b + a)
    return out


def _microprice(bp, bs, ap, as_):
    with np.errstate(invalid="ignore", divide="ignore"):
        micro = (ap[:, 0] * bs[:, 0] + bp[:, 0] * as_[:, 0]) / (bs[:, 0] + as_[:, 0])
    return {"microprice_bps": 1e4 * (micro / bp[:, 0] - 1)}


SNAPSHOT_BLOCKS = [_levels, _spread, _depth_imbalance, _microprice]


def book_features(bid_p, bid_s, ask_p, ask_s, blocks=SNAPSHOT_BLOCKS):
    """(n, k) float32 matrix and feature names for n books."""
    cols = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for block in blocks:
            cols.update(block(bid_p, bid_s, ask_p, ask_s))
    names = list(cols)
    return np.column_stack([np.asarray(cols[n], float) for n in names]).astype(np.float32), names


def feature_names(blocks=SNAPSHOT_BLOCKS):
    one = arrays_from_rows(np.array([[101_0000, 1, 100_0000, 1] * LEVELS]))
    return book_features(*one, blocks=blocks)[1]


REQUEST_FEATURES = ["current_cost_bps", "horizon", "quantity"]
