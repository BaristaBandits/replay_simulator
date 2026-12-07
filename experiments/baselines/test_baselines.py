"""python -m pytest -q experiments/baselines/test_baselines.py"""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exec_forecast"))

from lobster_replay.runner import run_trajectory  # noqa: E402
from lobster_replay.strategies import make_strategy, twap_schedule  # noqa: E402

import baseline_strategies as B  # noqa: E402
from test_exec_forecast import obs_of, raw_row, synthetic_day  # noqa: E402

NAMES = ["exp_front", "exp_back", "u_shape", "depth_adaptive"]


def sched(name, N, K=10):
    s = B.make_baseline(name)
    s.reset(N, K)
    return list(s.schedule)


@pytest.mark.parametrize("N", [800, 805, 1001, 1500, 7, 1])
@pytest.mark.parametrize("name", ["exp_front", "exp_back", "u_shape"])
def test_schedules_are_integer_non_negative_and_sum_to_n(name, N):
    s = sched(name, N)
    assert len(s) == 10 and sum(s) == N and min(s) >= 0 and all(isinstance(v, int) for v in s)


def test_exp_formulas_and_monotonicity():
    K, a = 10, 0.25
    f = B.exp_weights(K, a, True)
    f = f / f.sum()
    assert np.allclose(f, np.exp(-a * np.arange(K)) / np.exp(-a * np.arange(K)).sum())
    s, b = sched("exp_front", 1200), sched("exp_back", 1200)
    assert all(x >= y for x, y in zip(s, s[1:])) and all(x <= y for x, y in zip(b, b[1:]))
    assert sum(abs(x - y) for x, y in zip(s, b[::-1])) <= 3     # mirror image up to rounding
    assert sum(s) == 1200


def test_u_shape_matches_closed_form():
    N, K, kappa, dt = 1200, 10, 0.5, 1.0
    a = np.exp(-kappa * dt)
    q0 = N / (2 + (K - 2) * (1 - a))
    qm = N * (1 - a) / (2 + (K - 2) * (1 - a))
    s = sched("u_shape", N)
    assert abs(s[0] - q0) <= 1 and abs(s[-1] - q0) <= 1
    assert all(abs(v - qm) <= 1 for v in s[1:-1])
    assert s[0] > max(s[1:-1]) and s[-1] > max(s[1:-1])
    assert 2 * q0 + (K - 2) * qm == pytest.approx(N)


def test_u_shape_limits_kappa_zero_is_ends_only_and_large_kappa_is_twap():
    w = B.u_weights(10, 0.0, 1.0)                                # a = 1: nothing in the middle
    assert w[0] == pytest.approx(0.5) and w[-1] == pytest.approx(0.5) and np.allclose(w[1:-1], 0)
    w = B.u_weights(10, 50.0, 1.0)                               # a -> 0: equal slices
    assert np.allclose(w, 1 / 10, atol=1e-6)


def test_largest_remainder_is_deterministic_and_exact():
    for N in range(0, 60):
        q = B.largest_remainder([1, 1, 1], N)
        assert q.sum() == N and q.max() - q.min() <= 1
        assert list(q) == sorted(q, reverse=True)                # extra shares go to the earliest indices


def test_depth_adaptive_formula_cases():
    S = B.DepthAdaptiveTWAP()
    S.reset(1000, 10)
    book = lambda depth, x, k=0: obs_of([100.0, 99.99], [depth, 9999.0], x, k=k)
    w = 1000 / 10
    assert S.decide(book(5000, 1000)) == round(2 * w)            # abundant liquidity: sell up to 2 x TWAP
    assert S.decide(book(40, 1000)) == round(max(0.5 * w, 40))   # scarce but above the floor: sell the depth
    assert S.decide(book(10, 1000)) == round(0.5 * w)            # very scarce: floor at half the TWAP slice
    assert S.decide(book(100, 1000)) == 100                      # in between: sell what the best bid holds
    assert S.decide(book(5000, 30, k=3)) == round(2 * 30 / 7)    # K = 7 steps left; capped by remaining otherwise
    assert S.decide(book(5000, 1, k=0)) == 0                     # tiny inventory: 0.2 rounds to 0 (the final instant sells it)
    assert S.decide(book(5000, 777, k=9)) == 777                 # terminal liquidation
    assert S.decide(book(5000, 0, k=2)) == 0


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("name", NAMES + ["immediate"])
def test_inventory_proceeds_and_terminal_liquidation_on_random_days(seed, name):
    ob, times = synthetic_day(seed, n_snap=80, sizes=(1, 60))
    strat = make_strategy({"name": "immediate"}) if name == "immediate" else B.make_baseline(name)
    s, ch, _, _ = run_trajectory(ob, times, 0.0, 400, 10, 1, 0.0, strat, "x")
    filled = sum(c["filled_quantity"] for c in ch)
    assert s["total_filled"] == filled and s["total_filled"] + s["total_unfilled"] == 400
    assert s["total_proceeds"] == pytest.approx(sum(c["proceeds"] for c in ch))
    assert all(c["requested_quantity"] <= c["remaining_inventory_before"] for c in ch)
    if name != "immediate":
        assert ch[-1]["requested_quantity"] == ch[-1]["remaining_inventory_before"]


def test_partial_fill_then_terminal_liquidation_of_the_leftover():
    rows = np.array([raw_row([(1_000_000 - 100 * j, 30) for j in range(10)])] * 10 +
                    [raw_row([(1_000_000, 5)])] * 40)
    times = np.linspace(0, 40, 50)
    s, ch, _, _ = run_trajectory(rows, times, 0.0, 300, 10, 1, 0.0, B.make_baseline("exp_front"), "x")
    assert s["completion_rate"] == pytest.approx(s["total_filled"] / 300)
    assert ch[-1]["requested_quantity"] == ch[-1]["remaining_inventory_before"]


def test_baselines_are_causal_and_deterministic():
    ob, times = synthetic_day(3)
    out = []
    for _ in range(2):
        r = [run_trajectory(ob, times, 0.0, 500, 10, 1, 0.0, B.make_baseline(n), "x")[0]["total_proceeds"] for n in NAMES]
        out.append(r)
    assert out[0] == out[1]
    ob2 = ob.copy()
    ob2[times > 12] = ob2[0]                                     # change everything after the last decision (t = 9)
    a = [run_trajectory(ob, times, 0.0, 500, 10, 1, 0.0, B.make_baseline(n), "x")[0]["total_proceeds"] for n in NAMES]
    b = [run_trajectory(ob2, times, 0.0, 500, 10, 1, 0.0, B.make_baseline(n), "x")[0]["total_proceeds"] for n in NAMES]
    assert a == b
