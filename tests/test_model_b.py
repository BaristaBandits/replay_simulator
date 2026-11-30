"""
Model B regression tests.

* rho = 0 is checked against an independent, test-only historical-reset reference (latest
  snapshot at or before each decision -> book_from_row -> price-priority fills), with no Model B
  code involved.
* rho > 0 carries impact; rho = 1 trades against the persistent shadow book P.
"""
from pathlib import Path

import numpy as np
import pytest

from lobster_replay.book import PRICE_SCALE, book_from_row
from lobster_replay.execution import sweep_sell
from lobster_replay.impact import ShadowBook, bid_side
from lobster_replay.twap_sweep import RhoChildBook, run_child_orders

TICK = 100
DUMMY_BID, DUMMY_ASK = -9_999_999_999, 9_999_999_999


# ------------------------------------------------------------------ synthetic LOBSTER rows
def make_row(top, bid_sizes, n_levels=10):
    """Raw LOBSTER row: occupied bid levels first, dummy-padded; asks one tick above the best bid."""
    row = []
    for i in range(n_levels):
        ask = (top + (i + 1) * TICK, 100)
        bid = (top - i * TICK, int(bid_sizes[i])) if i < len(bid_sizes) else (DUMMY_BID, 0)
        row += [ask[0], ask[1], bid[0], bid[1]]
    return row


def random_day(seed, n_rows=300):
    rng = np.random.default_rng(seed)
    rows, top = [], 1_000_000
    for _ in range(n_rows):
        top += int(rng.integers(-2, 3)) * TICK
        n_occ = int(rng.choice([10, 10, 10, 8, 6]))
        rows.append(make_row(top, rng.integers(1, 400, n_occ)))
    gaps = rng.exponential(0.3, n_rows)
    gaps[rng.random(n_rows) < 0.2] = 0.0                     # duplicate timestamps, as in LOBSTER
    return np.array(rows, dtype=np.int64), 34200.0 + np.cumsum(gaps)


# ------------------------------------------------------------------ independent reference
def reference_child(orderbook, times, t, q):
    """Historical reset: latest snapshot at or before t, untouched, price-priority execution."""
    j = int(np.searchsorted(times, t, side="right") - 1)
    book = book_from_row(orderbook[j], 10)
    prices = [int(round(p * PRICE_SCALE)) for p in book.bid_prices]
    sizes = [float(s) for s in book.bid_sizes]
    rem, fills = float(q), []
    for p, s in zip(prices, sizes):
        if rem <= 0:
            break
        f = min(rem, s)
        fills.append((p, f))
        rem -= f
    filled = q - rem
    proceeds = sum(p * f for p, f in fills) / PRICE_SCALE
    ref = sweep_sell(book, int(q))                               # cross-check with the shared executor
    assert ref.filled_quantity == filled and ref.proceeds == pytest.approx(proceeds)
    return {"snapshot": j, "book": list(zip(prices, sizes)), "fills": fills, "filled": filled, "unfilled": rem,
            "proceeds": proceeds, "avg": proceeds / filled if filled else np.nan,
            "levels": len(fills), "beyond": sum(f for _, f in fills[1:])}


def model_b(res, q):
    fills, unfilled, book, j = res
    filled = q - unfilled
    proceeds = sum(p * f for p, f in fills) / PRICE_SCALE
    return {"snapshot": j, "book": [(int(p), float(x)) for p, x in book], "fills": [(int(p), float(f)) for p, f in fills],
            "filled": filled, "unfilled": unfilled, "proceeds": proceeds,
            "avg": proceeds / filled if filled else np.nan, "levels": len(fills),
            "beyond": sum(f for _, f in fills[1:])}


def assert_equal(b, r):
    assert b["snapshot"] == r["snapshot"]
    assert b["book"] == r["book"]                                  # prices and quantities
    assert b["fills"] == r["fills"]                                # allocation at each price
    assert b["filled"] == r["filled"] and b["unfilled"] == r["unfilled"]
    assert b["proceeds"] == pytest.approx(r["proceeds"], abs=1e-9)
    assert (np.isnan(b["avg"]) and np.isnan(r["avg"])) or b["avg"] == pytest.approx(r["avg"], abs=1e-12)
    assert b["levels"] == r["levels"] and b["beyond"] == r["beyond"]


def compare_rho0(orderbook, times, decisions, quantities):
    qs = np.resize(np.asarray(quantities, dtype=float), len(decisions))     # cycle a short list
    out = run_child_orders(orderbook, times, decisions, qs, rho=0.0)
    for res, t, q in zip(out, decisions, qs):
        assert_equal(model_b(res, q), reference_child(orderbook, times, t, q))
    return out


# ------------------------------------------------------------------ rho = 0 equivalence
def test_rho0_consecutive_children_same_snapshot_see_untouched_book():
    """Most important regression: no snapshot between children -> identical historical book."""
    ob = np.array([make_row(1_000_000, [100] * 10)], dtype=np.int64)
    times = np.array([34200.0])
    out = compare_rho0(ob, times, [34201.0, 34202.0, 34203.0, 34204.0], [150, 150, 40, 999])
    books = [res[2] for res in out]
    assert all(b == books[0] for b in books)                       # every child sees the same H
    assert out[1][0] == [(1_000_000, 100.0), (999_900, 50.0)]        # second child not depleted by the first


def test_rho0_with_snapshots_between_children():
    ob = np.array([make_row(1_000_000, [100] * 10), make_row(1_000_000, [30, 80] + [100] * 8),
                   make_row(1_000_100, [10] * 10), make_row(999_900, [250] * 6)], dtype=np.int64)
    times = np.array([0.0, 0.4, 0.4, 2.7])                          # duplicate timestamps
    compare_rho0(ob, times, [0.0, 0.4, 1.0, 2.0, 2.7, 3.5, 4.0], 120)


@pytest.mark.parametrize("q", [1, 17, 100, 333, 950, 5000])
def test_rho0_different_child_quantities(q):
    ob, times = random_day(1)
    compare_rho0(ob, times, np.linspace(times[0], times[-1], 25), q)


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_rho0_multiple_starting_windows(seed):
    ob, times = random_day(seed)
    for start in np.quantile(times, [0.0, 0.3, 0.6]):
        compare_rho0(ob, times, start + np.arange(12) * 0.25, [50, 200, 75])


def test_rho0_full_trajectory_random_quantities():
    ob, times = random_day(5, n_rows=600)
    rng = np.random.default_rng(6)
    dec = np.sort(rng.uniform(times[0], times[-1], 80))
    dec[10:14] = dec[10]                                            # several children at one snapshot
    compare_rho0(ob, times, dec, rng.integers(1, 1500, len(dec)))


DATA = Path(__file__).resolve().parents[1] / "data/raw/lobster/aapl_2012-06-21"


@pytest.mark.skipif(not (DATA / "AAPL_2012-06-21_34200000_57600000_orderbook_10.csv").exists(),
                    reason="LOBSTER CSVs not extracted")
def test_rho0_on_real_aapl_windows():
    from lobster_replay.data import load_lobster
    from lobster_replay.simulation import starting_times
    pre = str(DATA / "AAPL_2012-06-21_34200000_57600000_")
    d = load_lobster(pre + "message_10.csv", pre + "orderbook_10.csv")
    ob, times = d.orderbook.to_numpy(np.int64), d.times
    for start in starting_times()[::60]:                            # 10:00, 11:00, ..., 15:00
        for dt in (0.001, 1.0, 5.0):                                # 1 ms forces shared snapshots
            compare_rho0(ob, times, start + np.arange(20) * dt, [100, 250, 40, 700])


# ------------------------------------------------------------------ rho > 0 carries impact
def _book(top=1_000_000, sizes=(100,) * 10, rho=0.5):
    return RhoChildBook(*bid_side(make_row(top, sizes)), rho)


def test_same_snapshot_second_child_sees_mixed_book_not_cached_post_trade_book():
    for rho in (0.25, 0.5, 0.75, 1.0):
        bk = _book(rho=rho)
        f1, _, _ = bk.trade(150)                                    # 100 @ 1_000_000, 50 @ 999_900
        S2 = dict(bk.current())
        # S = (1 - rho) H + rho (H - f1) = H - rho f1 at the touched prices
        assert S2.get(1_000_000, 0.0) == pytest.approx(100 - rho * 100)
        assert S2[999_900] == pytest.approx(100 - rho * 50)
        assert S2[999_800] == 100


def test_rho_positive_after_snapshot_matches_shadow_book_rule():
    rho = 0.5
    bk = _book(rho=rho)
    bk.trade(150)
    nxt = make_row(1_000_000, [130, 60] + [100] * 8)
    bk.step(*bid_side(nxt))
    H = dict(zip(*[x.tolist() for x in bid_side(nxt)[:2]]))
    P = {1_000_000: max(0, 0 + 130 - 100), 999_900: max(0, 50 + 60 - 100)}   # ShadowBook update
    S = dict(bk.current())
    for p, h in H.items():
        assert S.get(p, 0.0) == pytest.approx((1 - rho) * h + rho * P.get(p, h))


def test_rho1_trades_against_persistent_shadow_book():
    ob = np.array([make_row(1_000_000, [100] * 10), make_row(1_000_000, [100] * 10)], dtype=np.int64)
    times = np.array([0.0, 1.5])
    out = run_child_orders(ob, times, [0.0, 1.0, 2.0], 100, rho=1.0)
    assert [r[0][0][0] for r in out] == [1_000_000, 999_900, 999_800]           # impact persists
    bk = _book(rho=1.0)
    bk.trade(250)
    assert dict(bk.current()) == {p: v for p, v in bk.sb.P.items() if v > 0}     # S == P
    out0 = run_child_orders(ob, times, [0.0, 1.0, 2.0], 100, rho=0.0)
    assert [r[0][0][0] for r in out0] == [1_000_000] * 3                          # rho = 0 recovers
