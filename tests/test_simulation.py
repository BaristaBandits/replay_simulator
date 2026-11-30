import numpy as np
import pytest

from lobster_replay.simulation import latest_snapshot_index, starting_times


def test_starting_window():
    s = starting_times()
    assert s[0] == 36000.0 and s[-1] == 55800.0 and len(s) == 331
    assert np.allclose(np.diff(s), 60.0)


def test_latest_snapshot_index_uses_last_row_at_or_before_time():
    times = np.array([10.0, 10.0, 11.5, 12.0])          # duplicate timestamps as in LOBSTER
    assert latest_snapshot_index(times, 10.0) == 1
    assert latest_snapshot_index(times, 11.9) == 2
    assert latest_snapshot_index(times, 99.0) == 3
    with pytest.raises(ValueError):
        latest_snapshot_index(times, 9.99)


def _row(bid_sizes):
    r = []
    for i, b in enumerate(bid_sizes):
        r += [1_000_100 + i * 100, 100, 1_000_000 - i * 100, b]
    return r


def test_model_B_driver_rho0_recovers_and_rho1_persists():
    import numpy as np
    from lobster_replay.twap_sweep import run_child_orders
    ob = np.array([_row([100] * 10)] * 3, dtype=np.int64)
    times = np.array([0.0, 0.5, 1.5])
    r0 = run_child_orders(ob, times, [0.0, 1.0, 2.0], 100, rho=0.0)
    assert [f for f, *_ in r0] == [[(1_000_000, 100.0)]] * 3                 # full replenishment
    r1 = run_child_orders(ob, times, [0.0, 1.0, 2.0], 100, rho=1.0)
    assert [f[0][0] for f, *_ in r1] == [1_000_000, 999_900, 999_800]        # impact persists
