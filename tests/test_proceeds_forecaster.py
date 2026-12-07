import numpy as np
import pandas as pd
import pytest

from lobster_replay import features as FE
from lobster_replay import proceeds_forecaster as PF
from lobster_replay import targets as T
from lobster_replay.book import book_from_row
from lobster_replay.strategies import Observation

EA, EB = 9_999_999_999, -9_999_999_999


def row(asks, bids, levels=10):
    asks = [(round(p * 1e4), s) for p, s in asks] + [(EA, 0)] * (levels - len(asks))
    bids = [(round(p * 1e4), s) for p, s in bids] + [(EB, 0)] * (levels - len(bids))
    return np.array([x for (ap, as_), (bp, bs) in zip(asks, bids) for x in (ap, as_, bp, bs)], np.int64)


def full_book(bid=100.00, size=300):
    return row([(bid + 0.02 + 0.01 * k, 200 + k) for k in range(10)],
               [(bid - 0.01 * k, size + 10 * k) for k in range(10)])


def obs_from_row(r):
    ob = book_from_row(r)
    return Observation(time=0, decision_index=0, n_decisions=1, elapsed=0, time_remaining=1, parent_quantity=1,
                       remaining=1, bid_prices=ob.bid_prices, bid_sizes=ob.bid_sizes.astype(float),
                       ask_prices=ob.ask_prices, ask_sizes=ob.ask_sizes.astype(float), best_bid=ob.best_bid,
                       best_bid_size=float(ob.bid_sizes[0]), best_ask=ob.best_ask, mid=0, spread=0, depth5=0,
                       depth10=0)


# ---------------------------------------------------------------- features: units and consistency
def test_price_features_are_bps_relative_to_best_bid_and_scale_free():
    r = full_book(100.00)
    X, names = FE.book_features(*FE.arrays_from_rows(r[None]))
    f = dict(zip(names, X[0]))
    assert f["bid_px_bps_1"] == 0
    assert f["bid_px_bps_2"] == pytest.approx(1e4 * (99.99 / 100 - 1), rel=1e-5)
    assert f["ask_px_bps_1"] == pytest.approx(1e4 * (100.02 / 100 - 1), rel=1e-5)
    assert f["spread_cents"] == pytest.approx(2.0, rel=1e-5)
    assert f["bid_depth_3"] == 300 + 310 + 320 and f["ask_depth_1"] == 200
    assert f["imbalance_1"] == pytest.approx((300 - 200) / 500)
    micro = (100.02 * 300 + 100.00 * 200) / 500
    assert f["microprice_bps"] == pytest.approx(1e4 * (micro / 100 - 1), rel=1e-5)
    assert not any("mid" == n or n.endswith("_usd") for n in names)       # no absolute prices


def test_features_identical_for_raw_row_orderbook_and_observation():
    r = full_book(187.31)
    a = FE.book_features(*FE.arrays_from_rows(r[None]))[0]
    b = FE.book_features(*FE.arrays_from_book(book_from_row(r)))[0]
    c = FE.book_features(*FE.arrays_from_book(obs_from_row(r)))[0]
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_missing_levels_and_fractional_sizes_are_handled():
    import dataclasses
    r = row([(100.02, 50)], [(100.00, 30), (99.98, 20)])
    bp, bs, ap, as_ = FE.arrays_from_rows(r[None])
    assert np.isnan(bp[0, 2]) and bs[0, 2] == 0 and np.isnan(ap[0, 1])
    o = dataclasses.replace(obs_from_row(r), bid_sizes=np.array([30.5, 20.25]))   # simulated rho > 0 sizes
    bp, bs, _, _ = FE.arrays_from_book(o)
    R, F = FE.sweep(bp, bs, [40])
    assert F[0, 0] == pytest.approx(40) and R[0, 0] == pytest.approx(30.5 * 100 + 9.5 * 99.98)


def test_current_cost_is_persistence_target_and_nan_when_partial():
    r = row([(100.02, 50)], [(100.00, 100), (99.99, 100)])
    bp, bs, _, _ = FE.arrays_from_rows(r[None])
    c = FE.current_cost_bps(bp, bs, [100, 200, 300])[0]
    assert c[0] == pytest.approx(0)
    assert c[1] == pytest.approx(1e4 * ((100 * 100 + 100 * 99.99) / (200 * 100) - 1))
    assert np.isnan(c[2])


# ---------------------------------------------------------------- targets and timestamp alignment
def _write_day(tmp_path, date, times, rows):
    df = pd.DataFrame(rows, columns=[f"c{i}" for i in range(40)])
    grid = np.arange(T.SESSION[0] + 1, T.SESSION[1] + 1)
    idx = T.grid_index(times, grid)
    bdf = pd.DataFrame(np.asarray(rows)[idx], columns=df.columns)
    bdf.insert(0, "t", grid)
    (tmp_path / "book").mkdir(exist_ok=True)
    bdf.to_parquet(PF.book_path(date, tmp_path / "book"), index=False)
    T.save_curves(T.build_curves(times, np.asarray(rows), quantities=PF.QUANTITIES), date, tmp_path / "curves")


def test_targets_aligned_at_exactly_t_plus_h_and_partial_fills_excluded(tmp_path):
    # book changes once per second: best bid = 100.00 + 0.01 * k after second k; sizes shrink late
    first = T.ANALYSIS_WINDOW[0]
    times = np.array([T.SESSION[0] + 0.5] + [first + k + 0.5 for k in range(30)])
    rows = [full_book(100.00)] + [full_book(100.00 + 0.01 * k, size=300 if k < 20 else 10) for k in range(30)]
    _write_day(tmp_path, "d", times, rows)
    day = PF.make_day("d", window=(first + 1, first + 12), book_root=tmp_path / "book", curves_root=tmp_path / "curves")
    assert day.t[0] == first + 1 and day.n == 12
    # at t = first + 1 the book is k = 0; at t + 3 it is k = 3
    a, b = PF.HORIZONS.index(3), PF.QUANTITIES.index(100)
    expect = 1e4 * ((100.00 + 0.03) * 100 / (100 * (100.00 + 0.00)) - 1)
    assert day.y[a, 0, b] == pytest.approx(expect, rel=1e-6)
    assert day.bid[0] == pytest.approx(100.00)
    # once the book is thin (k >= 20, total bid depth 10*10 + 450 = 550) q = 1500 cannot fill
    a10, b15 = PF.HORIZONS.index(10), PF.QUANTITIES.index(1500)
    t_future = day.t + 10
    thin = t_future >= first + 20 + 1
    assert (~day.fut_full[a10, thin, b15]).all() and np.isnan(day.y[a10, thin, b15]).all()
    assert day.fut_full[a10, ~thin, b15].all()
    ex = PF.exclusion_table(day)
    assert ex.query("h == 10 and q == 1500")["frac_partial_future"].iloc[0] == pytest.approx(thin.mean())
    i, a_, b_ = PF.sample_triples(day, None, 0)
    assert day.fut_full[a_, i, b_].all() and len(i) == day.fut_full.sum()


# ---------------------------------------------------------------- prediction interface
class _ConstBooster:
    def __init__(self, value):
        self.value = value

    def predict(self, X, num_threads=1):
        return np.full(len(X), self.value)


def _const_model(value=-1.0, residual=False):
    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(PF.QUANTITIES),
           "feature_names": FE.feature_names() + FE.REQUEST_FEATURES, "residual": residual}
    return PF.LGBMProceedsForecaster(_ConstBooster(value), cfg)


def test_predict_matrix_returns_dollars_with_interpolation_and_zero():
    m = _const_model(-1.0)                                   # every prediction: -1 bp of q * bid
    r = full_book(150.00)
    hs, qs = [1, 5, 10], [0, 50, 100, 150, 1500]
    M = m.predict_matrix(r, hs, qs)
    assert M.shape == (3, 5)
    per_share = 150.00 * (1 - 1e-4)
    np.testing.assert_allclose(M[0], [0, 50 * per_share, 100 * per_share, 150 * per_share, 1500 * per_share])
    assert m.predict(r, 5, 150) == pytest.approx(M[1, 3])
    assert m.predict(obs_from_row(r), 5, 150) == pytest.approx(M[1, 3])


def test_predict_rejects_extrapolation():
    m, r = _const_model(), full_book()
    for h, q in ((0, 100), (11, 100), (2.5, 100), (1, 1501), (1, -1)):
        with pytest.raises(ValueError):
            m.predict(r, h, q)


def test_persistence_forecaster_returns_current_proceeds():
    r = full_book(100.00, size=300)
    p = PF.PersistenceForecaster()
    assert p.predict(r, 7, 300) == pytest.approx(300 * 100.00)
    assert p.predict(r, 1, 400) == pytest.approx(300 * 100.00 + 100 * 99.99)
    assert p.predict(r, 1, 0) == 0


def test_model_round_trip_save_load(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    names = FE.feature_names() + FE.REQUEST_FEATURES
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(names))).astype(np.float32)
    b = lgb.train({"verbose": -1, "num_leaves": 4}, lgb.Dataset(X, X[:, -1], feature_name=names), 5)
    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(PF.QUANTITIES), "feature_names": names}
    m = PF.LGBMProceedsForecaster(b, cfg)
    m.save(tmp_path / "m")
    m2 = PF.LGBMProceedsForecaster.load(tmp_path / "m")
    r = full_book()
    np.testing.assert_allclose(m.predict_matrix(r, [1, 10], [100, 1500]), m2.predict_matrix(r, [1, 10], [100, 1500]))


def test_residual_model_with_zero_correction_equals_persistence():
    r = full_book(123.45, size=170)
    m, p = _const_model(0.0, residual=True), PF.PersistenceForecaster()
    qs = [0, 60, 100, 350, 1000, 1500]
    np.testing.assert_allclose(m.predict_matrix(r, [1, 10], qs), p.predict_matrix(r, [1, 10], qs), rtol=1e-6)
