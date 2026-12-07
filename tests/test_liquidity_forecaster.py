import numpy as np
import pandas as pd
import pytest

from lobster_replay import features as FE
from lobster_replay import liquidity_forecaster as LF
from lobster_replay import proceeds_forecaster as PF
from lobster_replay import targets as T
from lobster_replay import temporal_features as TF
from lobster_replay import temporal_forecaster as TFC
from tests.test_proceeds_forecaster import full_book, obs_from_row, row
from tests.test_temporal_forecaster import _random_day

QS = LF.QUANTITIES


class _Const:
    kind = "const"

    def __init__(self, v=0.0):
        self.v = v

    def predict(self, X, num_threads=1):
        return np.full(len(X), self.v)


def _cfg(blocks, names):
    return {"horizons": list(LF.HORIZONS), "quantities": list(QS), "blocks": list(blocks), "feature_names": names}


def _snapshot_model(v=0.0):
    return LF.LiquidityForecaster(_Const(v), _cfg(("snapshot",), FE.feature_names() + LF.REQUEST_FEATURES))


# ---------------------------------------------------------------- the target
def test_quantity_grid_includes_small_sizes():
    assert QS == (50, 75, 80, 90, 100, 125, 150) + tuple(range(200, 1501, 100))
    assert [QS[i] for i in LF.JOINT_IDX] == list(PF.QUANTITIES)


def test_depth_cost_zero_in_best_bid_excludes_spread_and_nan_when_unfillable():
    r = row([(100.50, 50)], [(100.00, 100), (99.98, 100)])          # huge spread: must not matter
    bp, bs, _, _ = FE.arrays_from_rows(r[None])
    c, R, full = LF.depth_cost_bps(bp, bs, [50, 100, 150, 200, 300])
    assert c[0, 0] == 0 and c[0, 1] == 0                                # fits in the best bid
    assert c[0, 2] == pytest.approx(1e4 * (1 - (100 * 100.00 + 50 * 99.98) / (150 * 100.00)))
    assert c[0, 3] == pytest.approx(1e4 * (1 - (100 * 100.00 + 100 * 99.98) / (200 * 100.00)))
    assert np.isnan(c[0, 4]) and not full[0, 4]
    assert (c[0, :4] >= 0).all()


# ---------------------------------------------------------------- labels use t + h, features never do
def _write_day(tmp_path, date, rows, events=True):
    grid = np.arange(T.SESSION[0] + 1, T.SESSION[0] + 1 + len(rows))
    df = pd.DataFrame(rows, columns=[f"c{i}" for i in range(40)])
    df.insert(0, "t", grid)
    (tmp_path / "book").mkdir(exist_ok=True)
    df.to_parquet(PF.book_path(date, tmp_path / "book"), index=False)
    if events:
        ev = pd.DataFrame(np.random.default_rng(1).integers(0, 50, (len(rows), len(TF.EVENT_COLUMNS))).astype(float),
                          columns=TF.EVENT_COLUMNS)
        ev.insert(0, "t", grid)
        (tmp_path / "ev").mkdir(exist_ok=True)
        ev.to_parquet(TF.event_path(date, tmp_path / "ev"), index=False)
    return grid


def _day(tmp_path, rows, w0=40, w1=70, date="d"):
    grid = _write_day(tmp_path, date, rows)
    return LF.make_liq_day(date, window=(grid[w0], grid[w1]), book_root=tmp_path / "book", event_root=tmp_path / "ev")


def test_labels_are_depth_cost_at_exactly_t_plus_h_relative_to_future_best_bid(tmp_path):
    rows = _random_day(n=90)
    day = _day(tmp_path, rows)
    bp, bs, _, _ = FE.arrays_from_rows(rows)
    j0 = 40                                                           # window starts at grid index 40
    for a, h in ((0, 1), (6, 7), (9, 10)):
        for b in (0, 4, 20):
            q = QS[b]
            R, F = FE.sweep(bp[j0 + h:j0 + h + 1], bs[j0 + h:j0 + h + 1], [q])
            want = 1e4 * (1 - R[0, 0] / (q * bp[j0 + h, 0]))          # future book AND future best bid
            assert day.y[a, 0, b] == pytest.approx(want, rel=1e-9, abs=1e-9)
            assert day.R_fut[a, 0, b] == pytest.approx(R[0, 0])
    c, _, _ = LF.depth_cost_bps(bp[j0:j0 + 1], bs[j0:j0 + 1], QS)
    np.testing.assert_allclose(day.cur_cost[0], c[0], rtol=1e-6)
    assert (day.y[day.fut_full] >= 0).all()


def test_partial_future_sales_are_excluded_and_counted(tmp_path):
    rows = _random_day(n=90)
    for k in range(60, 90):                                           # thin book late in the day
        rows[k] = full_book(100.0, size=10)
    day = _day(tmp_path, rows, 40, 70)
    a10, b = LF.HORIZONS.index(10), QS.index(1500)
    thin = day.t + 10 >= T.SESSION[0] + 1 + 60
    assert (~day.fut_full[a10, thin, b]).all() and np.isnan(day.y[a10, thin, b]).all()
    ex = PF.exclusion_table(day)
    assert ex.query("h == 10 and q == 1500")["frac_partial_future"].iloc[0] == pytest.approx(thin.mean())
    i, a_, b_ = PF.sample_triples(day, None, 0)
    assert day.fut_full[a_, i, b_].all()


def test_features_do_not_depend_on_the_future(tmp_path):
    rows = _random_day(n=90)
    d1 = _day(tmp_path, rows)
    rows2 = rows.copy()
    rows2[52:] = _random_day(n=90, seed=7)[52:]                       # change everything after second 52
    d2 = _day(tmp_path / "x", rows2) if (tmp_path / "x").mkdir() is None else None
    # rows t = 40 .. 51 (window indices 0 .. 11) only use books <= 51
    for name in ("X", "Xt", "dcost", "Xe", "cur_cost"):
        np.testing.assert_array_equal(getattr(d1, name)[:12], getattr(d2, name)[:12])
    assert not np.array_equal(d1.y[:, :12], d2.y[:, :12])             # labels do change


# ---------------------------------------------------------------- reconstruction, clipping, NaN
def test_zero_correction_equals_persistence_and_reconstruction_formula():
    r = full_book(123.45, size=170)
    m, p = _snapshot_model(0.0), LF.LiquidityPersistence()
    qs = [0, 30, 50, 60, 80, 100, 130, 750, 1500]
    M = m.predict_matrix(r, [1, 10], qs)
    np.testing.assert_allclose(M, p.predict_matrix(r, [1, 10], qs), rtol=1e-9)
    bp, bs, _, _ = FE.arrays_from_rows(r[None])
    c = LF.depth_cost_bps(bp, bs, [150])[0][0, 0]
    assert m.predict(r, 3, 150) == pytest.approx(150 * 123.45 * (1 - c / 1e4))


def test_predicted_cost_is_clipped_at_zero_so_proceeds_never_exceed_best_bid_value():
    m = _snapshot_model(-500.0)                                      # absurdly negative correction
    r = full_book(100.0, size=100)
    qs = [50, 100, 500, 1400]                                         # visible bid depth is 1,450
    out = m.predict_matrix(r, [5], qs)
    cur = LF.LiquidityPersistence().predict_matrix(r, [5], qs)
    # cost clipped at 0 => proceeds q * bid; never above that and never below persistence for this model
    np.testing.assert_allclose(out[0], np.array(qs) * 100.0)
    assert (out >= cur - 1e-9).all()


def test_unfillable_quantities_give_nan_never_zero():
    r = row([(100.02, 50)], [(100.00, 120), (99.99, 100)])           # visible bid depth 220
    for f in (_snapshot_model(0.0), LF.LiquidityPersistence()):
        M = f.predict_matrix(r, [1, 10], [50, 100, 200, 220, 250, 1500])
        assert np.isfinite(M[:, :3]).all()
        # 220 is fillable but lies between the fillable grid size 200 and the unfillable 250: NaN, not a guess
        assert np.isnan(M[:, 3:]).all()
    # between two fillable grid sizes the answer stays finite
    assert np.isfinite(_snapshot_model(0.0).predict(r, 1, 175))


def test_interface_rules_zero_interpolation_and_range():
    m, r = _snapshot_model(0.0), full_book(150.0, size=400)
    assert m.predict(r, 2, 0) == 0
    lo, hi = m.predict(r, 2, 50), m.predict(r, 2, 75)
    assert m.predict(r, 2, 25) == pytest.approx(lo / 2)               # linear between 0 and 50
    assert m.predict(r, 2, 62.5) == pytest.approx((lo + hi) / 2)
    assert m.predict(obs_from_row(r), 2, 75) == pytest.approx(hi)     # Observation input
    for h, q in ((0, 100), (11, 100), (2.5, 100), (1, 1501), (1, -1)):
        with pytest.raises(ValueError):
            m.predict(r, h, q)


# ---------------------------------------------------------------- live == training, save / load
def test_live_features_equal_training_rows_and_roundtrip(tmp_path):
    rows = _random_day(n=90)
    day = _day(tmp_path, rows)
    for blocks in (("snapshot",), TFC.FEATURE_SETS["snap_temporal"], TFC.FEATURE_SETS["snap_temporal_event"]):
        f = LF.LiquidityForecaster(_Const(0.0), _cfg(blocks, day.names(blocks)))
        for i in (0, 5, day.n - 1):
            hist = TFC.BookHistory.from_day("d", int(day.t[i]), with_events="event" in blocks,
                                            book_root=tmp_path / "book", event_root=tmp_path / "ev")
            Xlive, bid = f.design(hist, np.array([1.0, 10.0]))
            a, b = np.repeat([0, 9], len(QS)), np.tile(np.arange(len(QS)), 2)
            Xtrain, _ = TFC.assemble(day, np.full(a.size, i), a, b, blocks)
            np.testing.assert_array_equal(Xlive, Xtrain)
            assert bid == pytest.approx(day.bid[i])
    # single book for snapshot-only; a temporal model refuses it
    f1 = LF.LiquidityForecaster(_Const(0.0), _cfg(("snapshot",), day.names(("snapshot",))))
    Xs, _ = f1.design(rows[50], np.array([3.0]))
    np.testing.assert_array_equal(Xs, TFC.assemble(day, np.full(21, 10), np.full(21, 2), np.arange(21), ("snapshot",))[0])
    f2 = LF.LiquidityForecaster(_Const(0.0), _cfg(TFC.FEATURE_SETS["snap_temporal"], day.names(TFC.FEATURE_SETS["snap_temporal"])))
    with pytest.raises(TypeError):
        f2.predict_matrix(rows[50], [1], [100])


def test_save_load_round_trip_lightgbm_and_ridge(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rows = _random_day(n=90)
    day = _day(tmp_path, rows)
    blocks = TFC.FEATURE_SETS["snap_temporal"]
    names = day.names(blocks)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, len(names))).astype(np.float32)
    X[:, -3] = np.abs(X[:, -3])
    b = lgb.train({"verbose": -1, "num_leaves": 4}, lgb.Dataset(X, X[:, 0], init_score=X[:, -3]), 5)
    f = LF.LiquidityForecaster(TFC._LGBMBackend(b), _cfg(blocks, names))
    f.save(tmp_path / "m")
    g = LF.LiquidityForecaster.load(tmp_path / "m")
    hist = TFC.BookHistory.from_day("d", int(day.t[3]), book_root=tmp_path / "book")
    np.testing.assert_allclose(f.predict_matrix(hist, [1, 10], [50, 100, 1500]), g.predict_matrix(hist, [1, 10], [50, 100, 1500]))
    Xd, _ = g.design(hist, np.array([3.0]))
    np.testing.assert_allclose(g.predict_norm(Xd), np.maximum(b.predict(Xd) + Xd[:, -3], 0))
    # ridge: base is added back after reload
    mean, scale = TFC.RidgeBackend.moments(X)
    Xr = X.copy()
    Xr[:, -2] = rng.choice(LF.HORIZONS, len(Xr))
    y = Xr[:, -3] + 0.3 * Xr[:, 0]
    r = TFC.solve_ridge(TFC.fit_ridge_stats(Xr, y, LF.HORIZONS, mean, scale), 1e-6, mean, scale, LF.HORIZONS)
    fr = LF.LiquidityForecaster(r, _cfg(blocks, names))
    fr.save(tmp_path / "r")
    np.testing.assert_allclose(LF.LiquidityForecaster.load(tmp_path / "r").predict_norm(Xr), np.maximum(y, 0), atol=1e-3)
