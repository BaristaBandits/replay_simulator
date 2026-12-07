import numpy as np
import pandas as pd
import pytest

from lobster_replay import features as FE
from lobster_replay import proceeds_forecaster as PF
from lobster_replay import targets as T
from lobster_replay import temporal_features as TF
from lobster_replay import temporal_forecaster as TFC
from tests.test_proceeds_forecaster import full_book, obs_from_row, row

QS = PF.QUANTITIES


def _random_day(n=80, seed=0):
    """n consecutive one-second books with a random-walk bid and random sizes."""
    rng = np.random.default_rng(seed)
    bid = 100 + 0.01 * np.cumsum(rng.integers(-1, 2, n))
    rows = []
    for k in range(n):
        sizes = rng.integers(50, 400, 10)
        rows.append(row([(bid[k] + 0.01 * (1 + rng.integers(0, 2)) + 0.01 * j, int(s)) for j, s in enumerate(sizes)],
                        [(bid[k] - 0.01 * j, int(s)) for j, s in enumerate(rng.integers(100, 500, 10))]))
    return np.array(rows)


# ---------------------------------------------------------------- causality and day boundaries
def test_temporal_features_are_causal_and_need_same_day_history():
    rows = _random_day()
    X, names, dc, _ = TF.book_history_features(*FE.arrays_from_rows(rows), QS)
    # first MAX_LOOKBACK rows lack some history -> NaN somewhere; later rows complete
    assert np.isnan(X[: TF.MAX_LOOKBACK]).any(axis=1).all()
    assert np.isfinite(X[TF.MAX_LOOKBACK:]).all() and np.isfinite(dc[TF.MAX_LOOKBACK:]).all()
    # changing the future does not change the past
    rows2 = rows.copy()
    rows2[50:] = _random_day(seed=9)[50:]
    X2, _, dc2, _ = TF.book_history_features(*FE.arrays_from_rows(rows2), QS)
    np.testing.assert_array_equal(X[:50], X2[:50])
    np.testing.assert_array_equal(dc[:50], dc2[:50])
    assert not np.array_equal(X[50:], X2[50:])


def test_lag_definitions():
    rows = _random_day()
    bp, bs, ap, as_ = FE.arrays_from_rows(rows)
    X, names, dc, dn = TF.book_history_features(bp, bs, ap, as_, QS)
    f = dict(zip(names, X[40]))
    assert f["dbid_bps_5s"] == pytest.approx(1e4 * (bp[40, 0] / bp[35, 0] - 1), rel=1e-5, abs=1e-4)
    assert f["dbid_depth_3_10s"] == pytest.approx(bs[40, :3].sum() - bs[30, :3].sum())
    r = 1e4 * np.diff((bp[:, 0] + ap[:, 0]) / 2) / ((bp[:-1, 0] + ap[:-1, 0]) / 2)
    assert f["vol_mid_bps_5s"] == pytest.approx(np.sqrt(np.mean(r[35:40] ** 2)), rel=1e-4)
    cost = FE.current_cost_bps(bp, bs, QS)
    assert dc[40, 3, dn.index("dcost_bps_2s")] == pytest.approx(cost[40, 3] - cost[38, 3], rel=1e-4, abs=1e-5)


def test_event_seconds_bins_messages_into_the_second_they_affect():
    grid = np.arange(100, 104)
    times = np.array([99.5, 100.0, 100.2, 101.0, 101.5, 102.7])
    types = np.array([1, 3, 4, 1, 2, 5])
    sizes = np.array([10, 20, 30, 40, 50, 60])
    dirs = np.array([1, -1, 1, -1, 1, -1])
    top = np.array([[1010000, 5, 1000000, 5]] * 6)
    top[3:, 3] = 9                                   # bid size 5 -> 9 at message 3 -> OFI +4
    ev = pd.DataFrame(TF.event_seconds(times, types, sizes, dirs, top, grid), columns=TF.EVENT_COLUMNS)
    assert ev.loc[0, "add_vol_bid"] == 10 and ev.loc[0, "cancel_vol_ask"] == 20   # tau <= 100 -> second 100
    assert ev.loc[1, "exec_vol_bid"] == 30 and ev.loc[1, "add_vol_ask"] == 40       # (100, 101]
    assert ev.loc[1, "ofi"] == 4 and ev.loc[2, "ofi"] == 0
    assert ev.loc[2, "cancel_vol_bid"] == 50 and ev.loc[3, "exec_vol_ask"] == 60
    Xe, names = TF.event_window_features(ev.to_numpy())
    f = dict(zip(names, Xe[3]))
    assert np.isnan(Xe[0, names.index("add_vol_bid_5s")])
    assert f["exec_vol_ask_1s"] == 60 and f["trade_imbalance_1s"] == 1.0


# ---------------------------------------------------------------- live features == training features
def _write_day(tmp_path, date, rows, with_events=True):
    grid = np.arange(T.SESSION[0] + 1, T.SESSION[0] + 1 + len(rows))
    bdf = pd.DataFrame(rows, columns=[f"c{i}" for i in range(40)])
    bdf.insert(0, "t", grid)
    (tmp_path / "book").mkdir(exist_ok=True)
    bdf.to_parquet(PF.book_path(date, tmp_path / "book"), index=False)
    T.save_curves(T.build_curves(grid.astype(float) - 0.5, rows, first=grid[0], last=grid[-1], quantities=QS),
                  date, tmp_path / "curves")
    if with_events:
        rng = np.random.default_rng(1)
        ev = pd.DataFrame(rng.integers(0, 50, (len(rows), len(TF.EVENT_COLUMNS))).astype(float),
                          columns=TF.EVENT_COLUMNS)
        ev.insert(0, "t", grid)
        (tmp_path / "ev").mkdir(exist_ok=True)
        ev.to_parquet(TF.event_path(date, tmp_path / "ev"), index=False)
    return grid


def _cfg(day, blocks):
    return {"horizons": list(PF.HORIZONS), "quantities": list(QS), "blocks": list(blocks),
            "feature_names": day.names(blocks)}


class _Echo:
    """Backend whose correction is 0; records the rows it is given."""
    kind = "echo"

    def predict(self, X, num_threads=1):
        self.X = X
        return np.zeros(len(X))


def test_live_history_features_equal_training_rows(tmp_path):
    rows = _random_day(n=90)
    grid = _write_day(tmp_path, "d", rows)
    window = (grid[40], grid[70])
    kw = dict(book_root=tmp_path / "book", curves_root=tmp_path / "curves", event_root=tmp_path / "ev")
    day = TFC.make_temporal_day("d", window=window, **kw)
    blocks = TFC.FEATURE_SETS["snap_temporal_event"]
    f = TFC.TemporalProceedsForecaster(_Echo(), _cfg(day, blocks))
    for i in (0, 7, day.n - 1):
        hist = TFC.BookHistory.from_day("d", int(day.t[i]), with_events=True, book_root=tmp_path / "book",
                                        event_root=tmp_path / "ev")
        Xlive, _ = f.design(hist, np.array([1.0, 10.0]))
        a = np.repeat([0, 9], len(QS))
        b = np.tile(np.arange(len(QS)), 2)
        Xtrain, _ = TFC.assemble(day, np.full(a.size, i), a, b, blocks)
        np.testing.assert_array_equal(Xlive, Xtrain)
    # a simulator Observation history gives the same features as raw rows
    h_obs = TFC.BookHistory()
    ev = TF.load_event_seconds("d", tmp_path / "ev")[1]
    j = int(np.searchsorted(grid, day.t[0]))
    for k in range(j - 30, j + 1):
        h_obs.push(grid[k], obs_from_row(rows[k]), ev[k])
    np.testing.assert_allclose(f.design(h_obs, np.array([1.0]))[0], f.design(
        TFC.BookHistory.from_day("d", int(day.t[0]), True, tmp_path / "book", tmp_path / "ev"), np.array([1.0]))[0])


def test_history_rejects_gaps_short_history_and_single_books(tmp_path):
    h = TFC.BookHistory().push(100, full_book())
    with pytest.raises(ValueError):
        h.push(102, full_book())
    with pytest.raises(ValueError):
        h.push(101.5, full_book())
    day_names = FE.feature_names() + [n for n in TF.book_history_features(
        *FE.arrays_from_rows(_random_day(40)), QS)[1]]
    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(QS), "blocks": ["snapshot"],
           "feature_names": day_names}
    f = TFC.TemporalProceedsForecaster(_Echo(), cfg)
    with pytest.raises(ValueError):
        f.predict_matrix(h, [1], [100])                      # 1 second of history < 31
    with pytest.raises(TypeError):
        f.predict_matrix(full_book(), [1], [100])


# ---------------------------------------------------------------- persistence base, ridge, save / load
def _history(rows, t0=1000):
    h = TFC.BookHistory()
    for k, r in enumerate(rows[-31:]):
        h.push(t0 + k, r)
    return h


def test_zero_correction_equals_persistence_and_base_is_added():
    rows = _random_day(n=40)
    day_like = TFC.TemporalDay.__new__(TFC.TemporalDay)
    _, nt, _, nd = TF.book_history_features(*FE.arrays_from_rows(rows), QS)
    names = nt + nd + FE.REQUEST_FEATURES
    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(QS), "blocks": ["temporal", "dcost"],
           "feature_names": names}
    hist = _history(rows)
    f = TFC.TemporalProceedsForecaster(_Echo(), cfg)
    qs = [0, 60, 100, 750, 1500]
    np.testing.assert_allclose(f.predict_matrix(hist, [1, 10], qs),
                               PF.PersistenceForecaster().predict_matrix(rows[-1], [1, 10], qs), rtol=1e-6)
    del day_like


def test_ridge_fit_recovers_a_linear_correction_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    n, k = 6000, 5
    X = rng.normal(size=(n, k + 3)).astype(np.float32)
    X[:, -2] = rng.choice(PF.HORIZONS, n)
    X[:, -3] = rng.normal(size=n)                              # current cost (base)
    corr = 0.5 * X[:, 0] - 0.2 * X[:, 1] * (X[:, -2] / 10)
    y = X[:, -3] + corr
    mean, scale = TFC.RidgeBackend.moments(X)
    m = TFC.solve_ridge(TFC.fit_ridge_stats(X, y, PF.HORIZONS, mean, scale), 1e-6, mean, scale, PF.HORIZONS)
    np.testing.assert_allclose(m.predict(X), corr, atol=1e-3)
    names = [f"f{j}" for j in range(k)] + FE.REQUEST_FEATURES
    f = TFC.TemporalProceedsForecaster(m, {"horizons": list(PF.HORIZONS), "quantities": list(QS),
                                           "blocks": ["temporal"], "feature_names": names})
    f.save(tmp_path / "r")
    g = TFC.TemporalProceedsForecaster.load(tmp_path / "r")
    np.testing.assert_allclose(g.predict_norm(X), y, atol=1e-3)     # base added back after reload


def test_lgbm_round_trip_through_history(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rows = _random_day(n=40)
    _, nt, _, nd = TF.book_history_features(*FE.arrays_from_rows(rows), QS)
    names = FE.feature_names() + nt + nd + FE.REQUEST_FEATURES
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, len(names))).astype(np.float32)
    b = lgb.train({"verbose": -1, "num_leaves": 4}, lgb.Dataset(X, X[:, 0], init_score=X[:, -3]), 5)
    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(QS), "blocks": ["snapshot", "temporal", "dcost"],
           "feature_names": names}
    f = TFC.lgbm_forecaster(b, cfg)
    f.save(tmp_path / "m")
    g = TFC.TemporalProceedsForecaster.load(tmp_path / "m")
    hist = _history(rows)
    np.testing.assert_allclose(f.predict_matrix(hist, [1, 10], [100, 1500]),
                               g.predict_matrix(hist, [1, 10], [100, 1500]))
    Xd, _ = g.design(hist, np.array([3.0]))
    np.testing.assert_allclose(g.predict_norm(Xd), b.predict(Xd) + Xd[:, -3])
