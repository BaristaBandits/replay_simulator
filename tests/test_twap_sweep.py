import numpy as np
import pytest

from lobster_replay.impact import ShadowBook, bid_side
from lobster_replay.twap_sweep import RhoChildBook

from test_impact import TICK, ladder, row


def mk(bids, rho):
    p, s, f = bid_side(row(bids))
    return RhoChildBook(p, s, f, rho)


def st(b, bids):
    p, s, f = bid_side(row(bids))
    b.step(p, s, f)


def test_rho0_is_model_A_snapshot_reset():
    b = mk(ladder(), 0.0)
    b.trade(250)
    st(b, ladder())
    fills, unfilled, book = b.trade(150)
    assert fills == [(1_000_000, 100.0), (999_900, 50.0)] and unfilled == 0      # untouched history


def test_single_child_matches_impact_study():
    for rho in (0.25, 0.5, 1.0):
        b = mk(ladder(), rho)
        b.trade(250)
        p, s, f = bid_side(row(ladder()))
        sb, _, _ = ShadowBook.after_sell(p, s, f, 250)
        nxt = ladder(sizes=(130, 90) + (100,) * 8)
        st(b, nxt); pp, ss, ff = bid_side(row(nxt)); sb.step(pp, ss, ff)
        got = dict(b.current())
        exp = dict(zip(*[x.tolist() for x in sb.book(rho)]))
        assert got == pytest.approx(exp)


def test_rho1_persistence_and_no_overfill():
    b = mk(ladder(), 1.0)
    b.trade(150)                                   # removes 100 @ best, 50 @ second
    st(b, ladder())                                # unchanged history: full persistence
    fills, _, _ = b.trade(100)
    assert fills == [(999_900, 50.0), (999_800, 50.0)]
    b2 = mk(ladder(sizes=(10,) * 10), 0.5)
    fills, unfilled, book = b2.trade(1000)
    assert sum(f for _, f in fills) == pytest.approx(sum(x for _, x in book)) and unfilled > 0
    assert all(v >= 0 for v in b2.sb.P.values())
