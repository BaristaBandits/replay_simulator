import numpy as np
import pytest

from lobster_replay.runner import decision_times, run_experiment, run_trajectory, validate_starts
from lobster_replay.simulation import starting_times
from lobster_replay.strategies import STRATEGIES, Strategy, TWAP, register, twap_schedule

from test_model_b import make_row


def full_day(depth=500, every=2.0, seed=0):
    """Synthetic day 09:30-16:00 with a snapshot every `every` seconds and a drifting book."""
    rng = np.random.default_rng(seed)
    times = np.arange(34200.0, 57600.0 + 1e-9, every)
    top, rows = 1_000_000, []
    for _ in times:
        top += int(rng.integers(-1, 2)) * 100
        rows.append(make_row(top, rng.integers(depth // 2, depth, 10)))
    return np.array(rows, dtype=np.int64), times


OB, TIMES = full_day()


def test_default_starting_windows():
    s = starting_times()
    assert len(s) == 331 and s[0] == 36000.0 and s[-1] == 55800.0 and np.allclose(np.diff(s), 60.0)
    valid, excluded = validate_starts(TIMES, s, [10])
    assert len(valid) == 331 and excluded == []


def test_excluded_starts_are_reported():
    ob, t = OB[TIMES <= 55805.0], TIMES[TIMES <= 55805.0]            # data ends before 15:30 + 10 s
    valid, excluded = validate_starts(t, starting_times(), [10])
    assert len(valid) == 330 and excluded[0]["start"] == 55800.0 and "terminal time" in excluded[0]["reason"]
    valid, excluded = validate_starts(TIMES[TIMES >= 36030.0], starting_times(), [10])
    assert excluded[0]["start"] == 36000.0 and "before the start" in excluded[0]["reason"]


def test_exactly_T_over_dt_decisions_and_none_at_deadline():
    t0 = 40000.0
    d = decision_times(t0, 10, 1)
    assert len(d) == 10 and d[0] == t0 and d[-1] == t0 + 9 and t0 + 10 not in d
    _, ch, _, _ = run_trajectory(OB, TIMES, t0, 1000, 10, 1, 0.0, TWAP())
    times = [c["decision_time"] for c in ch]
    assert times == [t0 + k for k in range(10)] and t0 + 10 not in times
    with pytest.raises(ValueError):
        decision_times(t0, 10, 3)


def test_twap_schedule_and_parent_inventory():
    assert twap_schedule(1003, 10) == [101, 101, 101] + [100] * 7 and sum(twap_schedule(1003, 10)) == 1003
    summ, ch, _, _ = run_trajectory(OB, TIMES, 40000.0, 1003, 10, 1, 0.0, TWAP())
    assert [c["requested_quantity"] for c in ch] == twap_schedule(1003, 10)
    assert summ["total_filled"] == 1003 and summ["total_unfilled"] == 0 and summ["n_decisions"] == 10


def test_twap_is_fixed_schedule_no_carry_forward():
    thin, t = full_day(depth=8)                                       # ~5-7 shares per level
    summ, ch, _, _ = run_trajectory(thin, t, 40000.0, 5000, 10, 1, 0.0, TWAP())
    assert [c["requested_quantity"] for c in ch] == [500] * 10        # unfilled shares not re-requested
    assert summ["total_unfilled"] > 0 and summ["total_unfilled"] == 5000 - summ["total_filled"]


def test_immediate_liquidation_sells_everything_first():
    summ, ch, _, _ = run_trajectory(OB, TIMES, 40000.0, 1200, 10, 1, 0.0, STRATEGIES["immediate"]())
    assert ch[0]["requested_quantity"] == 1200 and ch[0]["filled_quantity"] == 1200
    assert all(c["requested_quantity"] == 0 for c in ch[1:])


def test_strategy_cannot_request_more_than_remaining():
    class Greedy(Strategy):
        def decide(self, obs):
            return obs.remaining + 1
    with pytest.raises(ValueError, match="remaining inventory"):
        run_trajectory(OB, TIMES, 40000.0, 500, 10, 1, 0.0, Greedy())


def test_model_b_state_is_independent_across_starting_windows():
    starts = [40000.0, 40060.0, 40120.0]
    alone = {s: run_trajectory(OB, TIMES, s, 4000, 10, 1, 1.0, TWAP())[0] for s in starts}
    cfg = {"N": [4000], "T": [10], "dt": [1], "rho": [1.0], "strategies": [{"name": "twap"}],
           "start_first": starts[0], "start_last": starts[-1], "start_every": 60.0}
    tables, _ = run_experiment(OB, TIMES, cfg)                        # run in sequence
    for _, r in tables["trajectories"].iterrows():
        a = alone[r.starting_time]
        assert r.total_proceeds == pytest.approx(a["total_proceeds"]) and r.total_filled == a["total_filled"]


def test_strategy_state_is_reset_between_trajectories():
    @register("_counting")
    class Counting(Strategy):                                         # state that must not leak
        def reset(self, parent_quantity, n_decisions):
            super().reset(parent_quantity, n_decisions)
            self.calls = 0

        def decide(self, obs):
            self.calls += 1
            return min(self.calls, obs.remaining)

    s = Counting()
    a = run_trajectory(OB, TIMES, 40000.0, 100, 10, 1, 0.0, s)[0]
    b = run_trajectory(OB, TIMES, 40000.0, 100, 10, 1, 0.0, s)[0]     # same instance reused
    assert a["total_filled"] == b["total_filled"] == 55 and a["total_proceeds"] == pytest.approx(b["total_proceeds"])
    del STRATEGIES["_counting"]


def test_identical_starting_windows_across_strategies_and_unique_ids():
    cfg = {"N": [800, 1500], "T": [10], "dt": [1], "rho": [0.0], "start_every": 1800.0,
           "strategies": [{"name": "twap"}, {"name": "immediate"}, {"name": "example_template"}]}
    tables, rep = run_experiment(OB, TIMES, cfg)
    traj, ch = tables["trajectories"], tables["child_decisions"]
    sets = traj.groupby(["strategy_name", "N"]).starting_time.apply(lambda s: tuple(sorted(s)))
    assert sets.nunique() == 1 and len(sets.iloc[0]) == rep["n_valid"] == 12
    assert traj.trajectory_id.is_unique and set(ch.trajectory_id) == set(traj.trajectory_id)
    assert (ch.groupby("trajectory_id").size() == 10).all()
