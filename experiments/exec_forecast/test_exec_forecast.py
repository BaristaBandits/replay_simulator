"""Verification of the forecast-driven execution policies.

    python -m pytest -q experiments/exec_forecast/test_exec_forecast.py
"""
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
sys.path.insert(0, str(HERE))

from lobster_replay import features as FE  # noqa: E402
from lobster_replay.runner import run_trajectory  # noqa: E402
from lobster_replay.strategies import Observation, make_strategy, twap_schedule  # noqa: E402
from oracle import OracleSchedule, decision_books, oracle_schedule  # noqa: E402

import exec_forecasters as XF  # noqa: E402
import exec_policies as XP  # noqa: E402

EA, EB = 9_999_999_999, -9_999_999_999
ROOT = HERE.parents[1]


# ---------------------------------------------------------------------------------------------- helpers
def obs_of(prices, sizes, remaining, k=0, n=10, t=100.0):
    p, s = np.asarray(prices, float), np.asarray(sizes, float)
    return Observation(time=t, decision_index=k, n_decisions=n, elapsed=0.0, time_remaining=0.0,
                       parent_quantity=remaining, remaining=remaining, bid_prices=p, bid_sizes=s,
                       ask_prices=np.array([p[0] + 0.02]), ask_sizes=np.array([100.0]), best_bid=p[0],
                       best_bid_size=s[0], best_ask=p[0] + 0.02, mid=p[0] + 0.01, spread=0.02, depth5=s[:5].sum(),
                       depth10=s.sum())


def raw_row(bids, best_ask=1_010_000):
    asks = [(best_ask + 100 * j, 50) for j in range(10)]
    bids = list(bids) + [(EB, 0)] * (10 - len(bids))
    return np.array([x for (ap, a_s), (bp, bs) in zip(asks, bids) for x in (ap, a_s, bp, bs)], np.int64)


def synthetic_day(seed, n_snap=60, t_end=40.0, sizes=(1, 80), start_depth=None):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, t_end, n_snap))
    times[0] = 0.0
    rows = []
    for _ in range(n_snap):
        bid = 1_000_000 + 100 * int(rng.integers(-20, 21))
        rows.append(raw_row([(bid - 100 * j, int(rng.integers(*sizes))) for j in range(10)]))
    return np.array(rows), times


def concave_book(rng, levels=8):
    p = 100.0 - 0.01 * np.cumsum(rng.integers(0, 3, levels))
    return p, rng.integers(1, 40, levels).astype(float)


def exhaustive(x, K, A, cur, F, g):
    """Best total over every schedule: q0 in A; stages 1..K-2 multiples of g; stage K-1 takes the remainder.
    F(h, q) -> value or NaN (infeasible)."""
    best = -np.inf
    for q0 in A:
        r0 = x - q0
        c = cur(q0)
        if not np.isfinite(c):
            continue
        J = K - 1
        if r0 == 0:
            best = max(best, c)
            continue

        def rec(j, r):
            if j == J:
                v = F(j, r)
                return v if np.isfinite(v) else -np.inf
            out = -np.inf
            for s in range(0, r + 1, g):
                v = F(j, s)
                if np.isfinite(v):
                    out = max(out, v + rec(j + 1, r - s))
            return out
        best = max(best, c + rec(1, r0))
    return best


def table_forecast(M):
    """Forecast callable over a table M[h-1][q] (q = 0..qmax) used as XP's F(horizons, quantities)."""
    def F(hs, qs):
        return np.array([[M[int(h) - 1][int(q)] for q in qs] for h in np.atleast_1d(hs)], float)
    return F


# ---------------------------------------------------------------------------------- pure optimisers
@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("algo", ["greedy", "rollout", "mpc"])
def test_optimisers_match_exhaustive_search(seed, algo):
    rng = np.random.default_rng(seed)
    g = int(rng.choice([1, 2, 3]))
    x = int(rng.integers(3, 11))
    K = int(rng.integers(2, 5))
    qmax = x
    M = rng.normal(size=(K, qmax + 1)) * 5 + np.arange(qmax + 1)[None, :] * 10
    M[:, 0] = 0
    M[rng.random(M.shape) < 0.07] = np.nan                    # some infeasible forecasts
    M[:, 0] = 0
    curv = rng.normal(size=qmax + 1) * 5 + np.arange(qmax + 1) * 10
    curv[0] = 0
    A = XP.candidate_actions(x, 10 ** 6, int(twap_schedule(x, K)[0]), g)
    F = table_forecast(M)
    fut = XP.FUTURE[algo](x, K, A, lambda h, q: F(h, q), g)
    total = curv[A] + fut
    j, _ = XP.pick(A, total, twap_schedule(x, K)[0])
    Fj = lambda h, q: M[h - 1][q]
    if algo == "mpc":
        ref = exhaustive(x, K, A, lambda q: curv[q], Fj, g)
    elif algo == "greedy":
        ref = max([curv[q] + Fj(1, x - q) for q in A if np.isfinite(Fj(1, x - q))] or [-np.inf])
    else:
        vals = []
        for q in A:
            s = twap_schedule(int(x - q), K - 1)
            v = sum(Fj(h + 1, s[h]) for h in range(K - 1))
            vals.append(curv[q] + v)
        ref = max([v for v in vals if np.isfinite(v)] or [-np.inf])
    if np.isfinite(ref):
        assert j is not None and total[j] == pytest.approx(ref, abs=1e-9)
    else:
        assert j is None


@pytest.mark.parametrize("seed", range(25))
def test_mpc_dp_equals_exhaustive_with_grid_and_odd_inventory(seed):
    """Grid 3, inventory not a multiple of the grid: remainder rides on the final stage."""
    rng = np.random.default_rng(1000 + seed)
    g, x, K = 3, int(rng.integers(4, 14)), int(rng.integers(3, 5))
    M = rng.normal(size=(K, x + 1)) * 4
    M[:, 0] = 0
    curv = rng.normal(size=x + 1) * 4
    curv[0] = 0
    A = XP.candidate_actions(x, 10 ** 6, int(twap_schedule(x, K)[0]), g)
    assert x in A and 0 in A and int(twap_schedule(x, K)[0]) in A
    fut = XP.future_mpc(x, K, A, table_forecast(M), g)
    ref = exhaustive(x, K, A, lambda q: curv[q], lambda h, q: M[h - 1][q], g)
    assert (curv[A] + fut).max() == pytest.approx(ref, abs=1e-9)


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("algo", ["rollout", "mpc"])
def test_twap_is_optimal_under_exact_persistence(seed, algo):
    """Sufficient depth, independent books, forecast = current book: an equal split is optimal, the chosen
    action is the TWAP quantity, and its objective equals the exhaustive optimum (integer rounding included)."""
    rng = np.random.default_rng(seed)
    p, s = concave_book(rng)
    x, K = int(rng.integers(8, 14)), int(rng.integers(2, 5))
    if s.sum() < x:
        s[0] += x
    cur = lambda q: XF.book_proceeds(p, s, [q])[0][0]
    A = XP.candidate_actions(x, int(s.sum()), int(twap_schedule(x, K)[0]), 1)
    F = lambda h, q: np.tile(XF.book_proceeds(p, s, q)[0], (len(np.atleast_1d(h)), 1))
    fut = XP.FUTURE[algo](x, K, A, F, 1)
    total = np.array([cur(q) for q in A]) + fut
    j, _ = XP.pick(A, total, twap_schedule(x, K)[0])
    twap_q = twap_schedule(x, K)[0]
    assert A[j] == twap_q
    sched = twap_schedule(x, K)
    twap_value = sum(cur(q) for q in sched)                 # same book at every stage under persistence
    assert total[j] == pytest.approx(twap_value, rel=1e-12)
    ref = exhaustive(x, K, A, cur, lambda h, q: cur(q), 1)
    assert total[j] == pytest.approx(ref, rel=1e-12)


def test_twap_optimal_on_the_ten_share_grid():
    rng = np.random.default_rng(5)
    p, s = concave_book(rng, 10)
    s = s * 10
    x, K = 1000, 10
    A = XP.candidate_actions(x, int(s.sum()), 100, 10)
    F = lambda h, q: np.tile(XF.book_proceeds(p, s, q)[0], (len(np.atleast_1d(h)), 1))
    for algo in ("rollout", "mpc"):
        tot = XF.book_proceeds(p, s, A)[0] + XP.FUTURE[algo](x, K, A, F, 10)
        j, _ = XP.pick(A, tot, 100)
        assert A[j] == 100
        assert tot[j] == pytest.approx(10 * XF.book_proceeds(p, s, [100])[0][0], rel=1e-12)


def test_one_step_greedy_is_not_twap_under_persistence():
    rng = np.random.default_rng(1)
    p, s = concave_book(rng)
    x, K = 40, 5
    A = XP.candidate_actions(x, int(s.sum()), 8, 1)
    F = lambda h, q: np.tile(XF.book_proceeds(p, s, q)[0], (len(np.atleast_1d(h)), 1))
    tot = XF.book_proceeds(p, s, A)[0] + XP.future_greedy(x, K, A, F, 1)
    j, _ = XP.pick(A, tot, 8)
    assert A[j] > 8 and A[j] >= x / 2 - 5                    # myopic front-loading: far above the TWAP slice
    R = lambda q: XF.book_proceeds(p, s, [q])[0][0]
    assert tot[j] == pytest.approx(R(A[j]) + R(x - A[j]))   # objective: sell A[j] now, the rest at t + 1
    assert tot[j] > R(8) + R(x - 8) + 1e-9 or abs(tot[j] - (R(8) + R(x - 8))) < 1e-9


def test_k2_all_algorithms_coincide():
    rng = np.random.default_rng(3)
    x, K, g = 20, 2, 1
    M = rng.normal(size=(1, x + 1)) * 3
    M[:, 0] = 0
    A = XP.candidate_actions(x, 1000, 10, g)
    F = table_forecast(M)
    a = [XP.FUTURE[k](x, K, A, F, g) for k in ("greedy", "rollout", "mpc")]
    np.testing.assert_allclose(a[0], a[1])
    np.testing.assert_allclose(a[0], a[2])


# ---------------------------------------------------------------------------- tie-breaking and NaN rules
def test_tie_breaking_prefers_twap_quantity_then_closest_then_smaller():
    A = np.array([0, 10, 20, 30, 40])
    v = np.array([5.0, 7.0, 7.0, 7.0, 7.0 - 1e-3])
    assert A[XP.pick(A, v, 20)[0]] == 20                    # tied optimum includes the TWAP quantity
    assert A[XP.pick(A, v, 30)[0]] == 30
    assert A[XP.pick(A, v, 15)[0]] == 10                    # equidistant 10 and 20 -> smaller
    assert A[XP.pick(A, v, 100)[0]] == 30                   # closest tied optimum
    assert A[XP.pick(A, v + np.array([0, 1e-13, 0, 0, 0]), 20)[0]] == 20   # float noise is a tie
    assert XP.pick(A, np.array([np.nan] * 5), 20) == (None, 0)
    assert A[XP.pick(A, np.array([np.nan, 1, np.nan, 1, 0]), 30)[0]] == 30  # NaN excluded, deterministic


def _flat_obs(x=100, k=0, depth=1000):
    return obs_of([100.0, 99.99], [depth - 10, 10], x, k)


def test_fillable_but_unavailable_forecast_uses_exact_proceeds_and_is_logged():
    calls = []

    def fn(obs, hs, qs):
        out = np.full((len(hs), len(qs)), 1.0)
        out[:, qs == 50] = np.nan                           # fillable now, but no forecast: interpolation problem
        out[:, qs > 500] = np.nan                           # not fillable if depth is small
        calls.append(1)
        return out
    obs = obs_of([100.0, 99.0], [300.0, 100.0], 100)
    F = XP.Resolved(XF.CallableForecaster(fn), obs, 400)
    out = F([1, 2], [0, 50, 100, 600])
    assert out[0, 0] == 0 and out[1, 0] == 0
    assert out[0, 1] == pytest.approx(50 * 100.0)           # exact current proceeds, not zero
    assert out[0, 2] == 1.0
    assert np.isnan(out[:, 3]).all()                        # insufficient current depth: excluded
    assert F.interp_fallback == 2 and F.depth_nan == 2 and F.cells == 6


def test_policy_logs_fallback_when_no_feasible_schedule_and_never_uses_zero():
    # depth 60 < x = 200 with K = 3: the remaining shares can never be fully forecast -> no feasible schedule
    obs = obs_of([100.0], [60.0], 200, k=0, n=3)
    pol = XP.MPC(XF.PersistenceForecaster())
    pol.reset(200, 3)
    q = pol.decide(obs)
    rec = pol.log[0]
    assert rec["fallback_no_feasible"] and q == min(60, twap_schedule(200, 3)[0]) == 60
    assert rec["n_excluded"] == rec["n_candidates"]


# ------------------------------------------------------------------------------------ simulator runs
def run(ob, times, start, N, strat, T=10, dt=1):
    return run_trajectory(ob, times, start, N, T, dt, 0.0, strat, "x")


def policies_for(ob_times=None):
    out = {}
    for algo, cls in XP.POLICIES.items():
        out[f"{algo}+persistence"] = lambda cls=cls: cls(XF.PersistenceForecaster())
    return out


@pytest.mark.parametrize("static", ["concave", "flat"])
def test_persistence_rollout_and_mpc_reproduce_twap_exactly(static):
    book = [(1_000_000 - 100 * j, 30 + 5 * j) for j in range(10)] if static == "concave" else [(1_000_000, 5000)] + [(999_900, 10)] * 0
    rows = np.array([raw_row(book)] * 50)
    times = np.linspace(0, 40, 50)
    for N in (800, 1100, 1500) if static == "flat" else (100, 130, 247):
        tw = run(rows, times, 0.0, N, make_strategy({"name": "twap"}))
        for algo in ("rollout", "mpc"):
            s, ch, _, _ = run(rows, times, 0.0, N, XP.POLICIES[algo](XF.PersistenceForecaster(), grid=10 if N % 100 == 0 else 1))
            assert [c["requested_quantity"] for c in ch] == [c["requested_quantity"] for c in tw[1]], (algo, N)
            assert s["total_proceeds"] == pytest.approx(tw[0]["total_proceeds"], abs=1e-9)


@pytest.mark.parametrize("seed", range(12))
def test_inventory_proceeds_terminal_liquidation_and_oracle_bound(seed):
    rng = np.random.default_rng(seed)
    thin = seed % 3 == 0
    ob, times = synthetic_day(seed, sizes=(1, 12) if thin else (20, 120))

    def noisy(obs, hs, qs):
        base = np.array([XF.book_proceeds(obs.bid_prices, obs.bid_sizes, qs)[0]] * len(hs))
        return base * (1 + rng.normal(0, 3e-5, base.shape))        # forecasts that disagree with the book

    fcs = {"persistence": XF.PersistenceForecaster(), "noisy": XF.CallableForecaster(noisy)}
    for N in (50, 133, 400, 905):
        books = decision_books(ob, times, 0.0, 10, 1)
        sched, planned, _ = oracle_schedule(books, N)
        oracle, och, _, _ = run(ob, times, 0.0, N, OracleSchedule(sched))
        tw = run(ob, times, 0.0, N, make_strategy({"name": "twap"}))[0]
        if oracle["fully_completed"] and tw["fully_completed"]:
            assert tw["total_proceeds"] <= oracle["total_proceeds"] + 1e-9
        for algo in XP.POLICIES:
            for fname, f in fcs.items():
                pol = XP.POLICIES[algo](f, grid=10)
                s, ch, _, _ = run(ob, times, 0.0, N, pol)
                filled = [c["filled_quantity"] for c in ch]
                # inventory conservation and proceeds accounting use ACTUAL fills
                assert s["total_filled"] == pytest.approx(sum(filled))
                assert s["total_unfilled"] == pytest.approx(N - sum(filled))
                assert s["total_proceeds"] == pytest.approx(sum(c["proceeds"] for c in ch))
                before = N
                for c in ch:
                    assert c["remaining_inventory_before"] == pytest.approx(before)
                    before -= c["filled_quantity"]
                    assert c["requested_quantity"] <= c["remaining_inventory_before"] + 1e-9
                # terminal liquidation: the last child requests everything that is left
                assert ch[-1]["requested_quantity"] == pytest.approx(ch[-1]["remaining_inventory_before"])
                # never above the visible depth before the last decision
                for c in ch[:-1]:
                    assert c["requested_quantity"] <= c["top10_bid_depth"] + 1e-9
                if s["fully_completed"] and oracle["fully_completed"]:
                    assert s["total_proceeds"] <= oracle["total_proceeds"] + 1e-9, (algo, fname, N)
                if not s["fully_completed"]:                          # incomplete: reported, not hidden
                    assert s["completion_rate"] < 1 and s["total_unfilled"] > 0
                    assert not oracle["fully_completed"] or oracle["total_filled"] >= s["total_filled"]


def test_partial_fill_updates_inventory_from_actual_fills():
    # last book is thin: the terminal request cannot be filled completely
    rows = np.array([raw_row([(1_000_000 - 100 * j, 50) for j in range(10)])] * 10 +
                    [raw_row([(1_000_000, 5)])] * 40)       # thin from t = 8.2 s: only the last decision sees it
    times = np.linspace(0, 40, 50)
    s, ch, _, _ = run(rows, times, 0.0, 300, XP.MPC(XF.PersistenceForecaster()))
    assert ch[-1]["unfilled_quantity"] > 0 and s["total_unfilled"] == pytest.approx(ch[-1]["unfilled_quantity"])
    assert s["completion_rate"] == pytest.approx(s["total_filled"] / 300)
    assert s["completion_rate"] < 1
    assert ch[-1]["remaining_inventory_after"] == s["total_unfilled"]


def test_runs_are_deterministic():
    ob, times = synthetic_day(4)
    out = []
    for _ in range(2):
        pol = XP.MPC(XF.CallableForecaster(lambda o, h, q: np.array([XF.book_proceeds(o.bid_prices, o.bid_sizes, q)[0]] * len(h)) * 1.0001))
        out.append([c["requested_quantity"] for c in run(ob, times, 0.0, 700, pol)[1]])
    assert out[0] == out[1]


# ------------------------------------------------------------------------- the ridge forecasters, causality
MODELS = ROOT / XF.JOINT_DIR, ROOT / XF.LIQUIDITY_DIR
needs_models = pytest.mark.skipif(not all(m.exists() for m in MODELS), reason="trained models not present")


def smooth_day(seed, n=200):
    """One-second books (every second has a snapshot): random walk of the bid, random sizes."""
    rng = np.random.default_rng(seed)
    bid = 1_000_000 + 100 * np.cumsum(rng.integers(-1, 2, n))
    rows = [raw_row([(int(b) - 100 * j, int(rng.integers(30, 200))) for j in range(10)]) for b in bid]
    return np.array(rows), np.arange(n, dtype=float)


@needs_models
def test_history_is_causal_and_matches_the_models_own_feature_construction():
    ob, times = smooth_day(0)
    t = 120
    prov = XF.CausalHistory(ob, times)
    h = prov.at(t)
    assert prov.max_time_read <= t
    ob2 = ob.copy()
    ob2[t + 1:] = smooth_day(9)[0][t + 1:]                   # change only the future
    h2 = XF.CausalHistory(ob2, times).at(t)
    for a, b in zip(h.arrays(), h2.arrays()):
        np.testing.assert_array_equal(a, b)
    from lobster_replay import temporal_forecaster as TFC
    ref = TFC.BookHistory()
    for k in range(t - 30, t + 1):
        ref.push(k, ob[k])
    for a, b in zip(h.arrays(), ref.arrays()):
        np.testing.assert_array_equal(a, b)
    ob3 = ob.copy()
    ob3[t - 5] = smooth_day(11)[0][t - 5]                     # change the past: features DO change
    assert not np.array_equal(XF.CausalHistory(ob3, times).at(t).arrays()[0], h.arrays()[0])
    with pytest.raises(ValueError):
        prov.at(10)                                           # no warm-up
    with pytest.raises(ValueError):
        prov.at(100.5)


@needs_models
@pytest.mark.parametrize("cls", [XF.JointRidgeForecaster, XF.LiquidityRidgeForecaster])
def test_ridge_forecasts_ignore_the_future_equal_predict_matrix_and_follow_the_rules(cls):
    from lobster_replay import temporal_forecaster as TFC
    ob, times = smooth_day(2)
    t = 150
    f = cls(XF.CausalHistory(ob, times))
    obs = obs_of(*[a for a in (np.array([(1_000_000 - 100 * j) / 1e4 for j in range(10)]), np.full(10, 100.0))], 300)
    obs = Observation(**{**obs.__dict__, "time": float(t)})
    hs, qs = [1, 4, 10], [0, 40, 100, 333, 1000, 1500]
    M = f.matrix(obs, hs, qs)
    ref = TFC.BookHistory()
    for k in range(t - 30, t + 1):
        ref.push(k, ob[k])
    np.testing.assert_allclose(M, f.model.predict_matrix(ref, hs, qs), equal_nan=True)   # same numbers as the model
    assert (M[:, 0] == 0).all()                                                            # q = 0 -> $0
    ob2 = ob.copy()
    ob2[t + 1:] = smooth_day(8)[0][t + 1:]
    f2 = cls(XF.CausalHistory(ob2, times))
    np.testing.assert_array_equal(M, f2.matrix(obs, hs, qs))                               # future rows irrelevant
    for h, q in ((0, 100), (11, 100), (2.5, 100), (1, 1501), (1, -1)):
        with pytest.raises(ValueError):
            f.matrix(obs, [h], [q])
    assert len(f.cache) == 1 and f.n_computed == 1                                         # cached per decision time


@needs_models
def test_forecasters_refuse_models_not_trained_on_the_first_two_days():
    ob, times = smooth_day(0)
    prov = XF.CausalHistory(ob, times)
    for cls, final in ((XF.JointRidgeForecaster, "models/temporal_ridge"),
                       (XF.LiquidityRidgeForecaster, "models/liquidity_ridge_temporal")):
        if (ROOT / final).exists():
            with pytest.raises(ValueError):
                cls(prov, directory=ROOT / final)


@needs_models
def test_persistence_and_learned_policies_run_end_to_end_on_causal_history():
    ob, times = smooth_day(3, n=260)
    prov = XF.CausalHistory(ob, times)
    fcs = XF.make_forecasters(prov)
    results = {}
    for algo in XP.POLICIES:
        for fname, f in fcs.items():
            s, ch, _, _ = run(ob, times, 100.0, 800, XP.POLICIES[algo](f))
            assert s["total_filled"] == pytest.approx(sum(c["filled_quantity"] for c in ch))
            assert prov.max_time_read <= 110.0 + 1e-9
            results[algo, fname] = s["total_proceeds"]
    assert prov.max_time_read <= 110.0
    tw = run(ob, times, 100.0, 800, make_strategy({"name": "twap"}))[0]
    assert results["mpc", "persistence"] == pytest.approx(tw["total_proceeds"], abs=1e-9)
    assert results["rollout", "persistence"] == pytest.approx(tw["total_proceeds"], abs=1e-9)
