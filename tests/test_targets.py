import numpy as np
import pandas as pd
import pytest

from lobster_replay.book import book_from_row
from lobster_replay.execution import sweep_sell
from lobster_replay.simulation import latest_snapshot_index
from lobster_replay.targets import (build_curves, execution_metrics, future_index, grid_index,
                                    make_targets, sweep_curves, waiting_benefit_bps)

EA, EB = 9_999_999_999, -9_999_999_999


def row(asks, bids, levels=10):
    """Raw LOBSTER row from [(price $, size)] lists."""
    asks = [(round(p * 1e4), s) for p, s in asks] + [(EA, 0)] * (levels - len(asks))
    bids = [(round(p * 1e4), s) for p, s in bids] + [(EB, 0)] * (levels - len(bids))
    return [x for (ap, as_), (bp, bs) in zip(asks, bids) for x in (ap, as_, bp, bs)]


BOOK = row([(100.02, 300)], [(100.00, 100), (99.99, 200), (99.97, 50)])


def test_revenue_sweep_by_hand():
    from lobster_replay.targets import bid_arrays
    p, s = bid_arrays(np.array([BOOK]))
    R, F, lv = sweep_curves(p, s, (50, 100, 250, 350, 400))
    assert F[0].tolist() == [50, 100, 250, 350, 350]                       # partial at 400
    assert R[0, 0] == pytest.approx(50 * 100.00)
    assert R[0, 2] == pytest.approx(100 * 100.00 + 150 * 99.99)
    assert R[0, 3] == pytest.approx(100 * 100.00 + 200 * 99.99 + 50 * 99.97)
    assert R[0, 4] == R[0, 3]
    assert lv[0].tolist() == [1, 1, 2, 3, 3]


def test_sweep_matches_simulator_sweep_sell_on_random_books():
    rng = np.random.default_rng(0)
    from lobster_replay.targets import bid_arrays
    for _ in range(200):
        n = rng.integers(0, 11)
        prices = 150.0 - np.cumsum(rng.integers(1, 5, n)) / 100
        bids = [(p, int(rng.integers(1, 800))) for p in prices]
        r = row([(151.0, 100)], bids)
        p, s = bid_arrays(np.array([r]))
        qs = tuple(range(100, 1501, 100))
        R, F, _ = sweep_curves(p, s, qs)
        book = book_from_row(r)
        for k, q in enumerate(qs):
            ref = sweep_sell(book, q)
            assert F[0, k] == ref.filled_quantity
            assert R[0, k] == pytest.approx(ref.proceeds, rel=1e-12, abs=1e-9)


def test_partial_fill_cost_uses_filled_quantity_and_price_units():
    c = build_curves(np.array([0.5]), np.array([BOOK]), first=1, last=1, quantities=(400,))
    assert c["best_bid"][0] == 100.00 and c["best_ask"][0] == 100.02 and c["mid"][0] == pytest.approx(100.01)
    assert c["depth_3"][0] == 350 and c["notional_1"][0] == pytest.approx(100 * 100.00)
    m = execution_metrics(c, 400)
    assert m["F"][0] == 350 and not m["full"][0] and m["beyond_best"][0]
    R = 100 * 100.00 + 200 * 99.99 + 50 * 99.97
    assert m["avg_price"][0] == pytest.approx(R / 350)
    assert m["cost_bps"][0] == pytest.approx((100.01 * 350 - R) / (100.01 * 350) * 1e4)


def test_grid_uses_last_snapshot_at_or_before_t():
    times = np.array([0.2, 1.0, 1.7, 4.3])
    grid = np.arange(1, 6)
    idx = grid_index(times, grid)
    assert idx.tolist() == [latest_snapshot_index(times, g) for g in grid] == [1, 2, 2, 2, 3]


def test_future_alignment_physical_time_and_day_end():
    t = np.array([10, 11, 12, 14, 15])                  # gap at 13
    assert future_index(t, 1).tolist() == [1, 2, -1, 4, -1]
    assert future_index(t, 2).tolist() == [2, -1, 3, -1, -1]


def _two_books():
    b0 = row([(100.02, 300)], [(100.00, 100), (99.99, 200)])
    b1 = row([(100.03, 300)], [(100.01, 500)])
    return np.array([b0, b1])


def test_targets_and_decomposition():
    c = build_curves(np.array([0.5, 1.5]), _two_books(), first=1, last=2, quantities=(100, 300))
    tg = make_targets(c, 1)
    assert tg["has_future"].tolist() == [True, False]
    assert tg["dmid"][0] == pytest.approx(0.01) and np.isnan(tg["dmid"][1])
    assert tg["dbid"][0] == pytest.approx(0.01)
    assert tg["f_depth_1"][0] == 500 and tg["f_F_300"][0] == 300 and tg["f_full_300"][0] == 1
    total = tg["price_part_bps"] + tg["f_liq_part_bps_300"]
    assert total[0] == pytest.approx(tg["f_cost_rel_t_bps_300"][0])
    assert tg["f_cost_rel_t_bps_300"][0] == pytest.approx(0.0, abs=1e-9)   # future avg = mid_t
    gain = waiting_benefit_bps(c, tg, 300)
    now_avg = (100 * 100.00 + 200 * 99.99) / 300
    assert gain[0] == pytest.approx((100.01 - now_avg) / 100.01 * 1e4) and np.isnan(gain[1])


def test_targets_refuse_multi_day_frame():
    c = build_curves(np.array([0.5, 1.5]), _two_books(), first=1, last=2, quantities=(100,))
    both = pd.concat([c.assign(date="d1"), c.assign(date="d2")], ignore_index=True)
    with pytest.raises(ValueError):
        make_targets(both, 1)
