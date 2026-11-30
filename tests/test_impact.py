import numpy as np
import pytest

from lobster_replay.book import book_from_row
from lobster_replay.execution import sweep_sell
from lobster_replay.impact import ShadowBook, bid_side, fills_by_price, sell_cost

TICK = 100            # $0.01 in raw LOBSTER units


def row(bids, asks=None, n=10):
    """Raw LOBSTER orderbook row from [(price, size), ...] lists (dummy-padded to n levels)."""
    asks = asks or [(1_000_100 + i * TICK, 100) for i in range(n)]
    bids = list(bids) + [(-9_999_999_999, 0)] * (n - len(bids))
    asks = list(asks) + [(9_999_999_999, 0)] * (n - len(asks))
    out = []
    for (ap, a), (bp, b) in zip(asks, bids):
        out += [ap, a, bp, b]
    return np.array(out, dtype=np.int64)


def ladder(top=1_000_000, sizes=(100,) * 10):
    return [(top - i * TICK, s) for i, s in enumerate(sizes)]


def start(bids, q):
    p, s, full = bid_side(row(bids))
    return ShadowBook.after_sell(p, s, full, q)


def step(sb, bids):
    p, s, full = bid_side(row(bids))
    sb.step(p, s, full)
    return sb


def as_dict(book):
    return dict(zip(book[0].tolist(), book[1].tolist()))


def test_fills_match_existing_sweep_and_never_exceed_depth():
    bids = ladder(sizes=(30, 50, 0, 70, 100, 100, 100, 100, 100, 100))
    bids = [b for b in bids if b[1] > 0]
    p, s, _ = bid_side(row(bids))
    for q in (0, 10, 30, 95, 400, 5000):
        fills, unfilled = fills_by_price(p, s, q)
        ref = sweep_sell(book_from_row(row(bids)), q)
        assert sum(fills.values()) == ref.filled_quantity and unfilled == ref.unfilled_quantity
        assert all(fills[x] <= dict(zip(p, s))[x] for x in fills)
        assert sum(fills.values()) <= s.sum()


def test_initial_impact_identical_across_rho():
    sb, fills, unfilled = start(ladder(), 250)
    assert fills == {1_000_000: 100, 999_900: 100, 999_800: 50} and unfilled == 0
    books = [as_dict(sb.book(r)) for r in (0, 0.25, 0.5, 0.75, 1)]
    assert all(b == books[0] for b in books)
    assert 1_000_000 not in books[0] and books[0][999_800] == 50


def test_rho0_historical_rho1_persistent_and_convex_combination():
    sb, _, _ = start(ladder(), 250)
    hist = ladder(sizes=(120, 80, 100, 100, 100, 100, 100, 100, 100, 100))
    step(sb, hist)
    H = dict(hist)
    P = {p: max(0, {1_000_000: 0, 999_900: 0, 999_800: 50}.get(p, h) + H[p] - 100) for p, h in H.items()}
    assert as_dict(sb.book(0.0)) == {p: float(h) for p, h in H.items()}
    assert as_dict(sb.book(1.0)) == {p: float(v) for p, v in P.items() if v > 0}
    for r in (0.25, 0.5, 0.75):
        expect = {p: (1 - r) * H[p] + r * P[p] for p in H}
        assert as_dict(sb.book(r)) == pytest.approx({p: v for p, v in expect.items() if v > 0})


def test_rho_is_not_a_per_step_decay():
    sb, _, _ = start(ladder(), 100)
    for _ in range(5):                                   # unchanged history: deficit must not decay
        step(sb, ladder())
    assert as_dict(sb.book(0.5))[1_000_000] == pytest.approx(50.0)
    assert sb.deficit() == {1_000_000: 100}


def test_deficit_follows_min_rule_and_no_negative_quantities():
    rng = np.random.default_rng(0)
    sb, _, _ = start(ladder(), 180)
    D = {1_000_000: 100, 999_900: 80}
    for _ in range(200):
        sizes = tuple(int(x) for x in rng.integers(0, 150, 10))
        bids = [b for b in ladder(sizes=sizes) if b[1] > 0]
        prev_floor = sb.floor
        step(sb, bids)
        Hk = dict(bids)
        D = {p: min(Hk.get(p, 0), d) for p, d in D.items()
             if prev_floor is None or p >= prev_floor}
        D = {p: d for p, d in D.items() if d > 0 and p in sb.H}
        assert sb.deficit() == D
        for r in (0, 0.25, 0.5, 0.75, 1):
            assert (sb.book(r)[1] > 0).all()
        assert all(v >= 0 for v in sb.P.values())


def test_absolute_price_alignment_when_best_bid_changes():
    sb, _, _ = start(ladder(), 150)                      # deficit 100 @ 1_000_000, 50 @ 999_900
    # a new, higher best bid appears; old levels shift down one index but keep their prices
    bids = [(1_000_100, 40)] + ladder()[:9]
    step(sb, bids)
    b1 = as_dict(sb.book(1.0))
    assert b1[1_000_100] == 40                           # new price, unaffected
    assert 1_000_000 not in b1 and b1[999_900] == 50     # deficits stay attached to their prices
    # best bid drops: the old best price disappears inside the observed range -> deficit clears there
    step(sb, ladder()[1:])
    assert 1_000_000 not in as_dict(sb.book(1.0)) and sb.deficit() == {999_900: 50}


def test_prices_entering_and_leaving_observable_range():
    sb, _, _ = start(ladder(), 50)                       # deficit 50 at the best price
    deep = 1_000_000 - 9 * TICK
    # higher bids push the deepest price (999_100) out of the 10-level window: censored
    step(sb, [(1_000_100, 100)] + ladder()[:9])
    assert sb.n_leave == 1 and deep in sb.censored and deep not in sb.H
    assert sb.censored[deep][2] == 0                     # it carried no deficit
    # push the impacted price itself out of the window: censored with its deficit
    higher = [(1_000_000 + i * TICK, 100) for i in range(10, 0, -1)]
    step(sb, higher)
    assert 1_000_000 in sb.censored and sb.censored[1_000_000][2] == 50
    assert sb.n_leave_with_deficit == 1 and sb.censored_deficit_total == 50
    assert sb.deficit() == {}
    # the impacted price comes back into range: initialized unaffected, counted as reappearance
    step(sb, ladder())
    assert sb.deficit() == {} and sb.n_reappear >= 1 and as_dict(sb.book(1.0))[1_000_000] == 100


def test_partial_window_is_fully_observed():
    sb, _, _ = start(ladder()[:4], 50)                   # only 4 occupied levels: whole side observed
    assert sb.floor is None
    step(sb, ladder()[:2])
    assert sb.n_leave == 0                               # removed levels are genuine zeros, not censored


def test_sell_cost_on_fractional_book():
    f, u, pr = sell_cost(np.array([1_000_000, 999_900]), np.array([12.5, 10.0]), 20)
    assert f == 20 and u == 0 and pr == pytest.approx(12.5 * 1_000_000 + 7.5 * 999_900)
    f, u, _ = sell_cost(np.array([1_000_000]), np.array([5.0]), 20)
    assert f == 5 and u == 15
