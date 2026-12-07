"""Verification of the perfect-foresight oracle (non-causal benchmark).

    python -m pytest -q experiments/oracle/test_oracle.py
"""
import numpy as np
import pytest

from lobster_replay.runner import run_trajectory
from lobster_replay.strategies import make_strategy

from oracle import OracleSchedule, brute_force_optimum, child_value, decision_books, dp_optimum, oracle_schedule

EA, EB = 9_999_999_999, -9_999_999_999


def _book(rng, levels, base=1_000_000, tick=100):
    """Random bid book: descending distinct integer prices, integer sizes."""
    gaps = rng.integers(1, 4, levels)
    p = base + rng.integers(-5, 6) * tick - np.cumsum(gaps) * tick + gaps[0] * tick
    return p.astype(np.int64), rng.integers(1, 6, levels).astype(np.int64)


# ---------------------------------------------------------------- optimality on small synthetic problems
@pytest.mark.parametrize("seed", range(40))
def test_greedy_equals_brute_force_and_dp(seed):
    rng = np.random.default_rng(seed)
    K = int(rng.integers(1, 4))
    books = [_book(rng, int(rng.integers(1, 4))) for _ in range(K)]
    depth = sum(int(s.sum()) for _, s in books)
    for N in {0, 1, depth // 2, depth - 1, depth, depth + 3} - {-1}:
        q, v, _ = oracle_schedule(books, N)
        assert v == brute_force_optimum(books, N) == dp_optimum(books, N)
        assert sum(q) == min(N, depth)
        assert all(isinstance(x, int) and 0 <= x <= int(s.sum()) for x, (_, s) in zip(q, books))
        assert sum(child_value(*b, x) for b, x in zip(books, q)) == v   # price-priority sweep realises the plan


@pytest.mark.parametrize("seed", range(20))
def test_greedy_equals_dp_on_larger_problems_with_ties(seed):
    rng = np.random.default_rng(100 + seed)
    # 10 decisions x up to 10 levels; few distinct prices so cross-decision ties are common
    books = []
    for _ in range(10):
        L = int(rng.integers(0, 11))
        p = np.sort(rng.choice(np.arange(990_000, 1_001_000, 1000), size=L, replace=False))[::-1]
        books.append((p.astype(np.int64), rng.integers(1, 40, L).astype(np.int64)))
    for N in (0, 37, 150, 400, 10_000):
        assert oracle_schedule(books, N)[1] == dp_optimum(books, N)


def test_repeated_book_can_be_used_at_both_decisions():
    b = (np.array([1_000_000, 999_900]), np.array([5, 5]))
    q, v, _ = oracle_schedule([b, b], 10)
    assert q == [5, 5] and v == 10 * 1_000_000


# ---------------------------------------------------------------- through the existing simulator
def _row(bids, best_ask=1_010_000):
    asks = [(best_ask + 100 * j, 50) for j in range(10)]
    bids = list(bids) + [(EB, 0)] * (10 - len(bids))
    return np.array([x for (ap, as_), (bp, bs) in zip(asks, bids) for x in (ap, as_, bp, bs)], np.int64)


def _synthetic_day(seed, n_snap=40):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, 12, n_snap))
    times[0] = 0.0
    rows = []
    for _ in range(n_snap):
        bid = 1_000_000 + 100 * int(rng.integers(-20, 21))
        rows.append(_row([(bid - 100 * j, int(rng.integers(1, 60))) for j in range(10)]))
    return np.array(rows), times


@pytest.mark.parametrize("seed", range(15))
def test_simulated_proceeds_match_plan_and_beat_twap(seed):
    ob, times = _synthetic_day(seed)
    for N in (50, 200, 800, 5000):
        books = decision_books(ob, times, 0.0, 10, 1)
        q, planned, _ = oracle_schedule(books, N)
        s_or, ch, _, _ = run_trajectory(ob, times, 0.0, N, 10, 1, 0.0, OracleSchedule(q), "oracle")
        s_tw, _, _, _ = run_trajectory(ob, times, 0.0, N, 10, 1, 0.0, make_strategy({"name": "twap"}), "twap")
        assert s_or["total_proceeds"] == pytest.approx(planned / 1e4, abs=1e-6)
        assert [c["filled_quantity"] for c in ch] == q                     # no unfilled child
        assert s_or["total_filled"] == min(N, sum(int(s.sum()) for _, s in books))
        if s_or["fully_completed"] and s_tw["fully_completed"]:
            assert s_or["total_proceeds"] >= s_tw["total_proceeds"] - 1e-9
        # even if TWAP is incomplete, the oracle sells at least as many shares
        assert s_or["total_filled"] >= s_tw["total_filled"]


def test_oracle_rejects_mismatched_schedule():
    ob, times = _synthetic_day(0)
    with pytest.raises(ValueError):
        run_trajectory(ob, times, 0.0, 10, 10, 1, 0.0, OracleSchedule([11] + [0] * 9), "bad")
