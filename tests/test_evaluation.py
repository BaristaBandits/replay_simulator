import json

import numpy as np
import pandas as pd
import pytest

from lobster_replay.evaluation import aggregate_metrics, block_bootstrap_mean, paired_comparisons
from lobster_replay.runner import run_experiment, run_trajectory
from lobster_replay.strategies import STRATEGIES, TWAP, Strategy, register

from test_model_b import make_row
from test_runner import OB, TIMES, full_day


def flat_day(bids, every=1.0, top=1_000_000):
    t = np.arange(34200.0, 57600.0 + 1e-9, every)
    return np.array([make_row(top, bids)] * len(t), dtype=np.int64), t


def test_parent_and_execution_shortfall_formulas():
    ob, t = flat_day([50] * 10)                                       # 500 visible shares, constant book
    summ, ch, fills, levels = run_trajectory(ob, t, 40000.0, 1000, 10, 1, 1.0, TWAP())   # rho=1: depletes
    mid = (1_000_000 + 1_000_100) / 2 / 1e4
    assert summ["arrival_mid"] == pytest.approx(mid) and summ["terminal_mid"] == pytest.approx(mid)
    filled, unfilled, proceeds = summ["total_filled"], summ["total_unfilled"], summ["total_proceeds"]
    assert filled + unfilled == 1000 and unfilled > 0 and not summ["fully_completed"]
    avg = proceeds / filled
    assert summ["is_exec_bps"] == pytest.approx(1e4 * (mid - avg) / mid)
    assert summ["is_parent_bps"] == pytest.approx(1e4 * (1000 * mid - (proceeds + unfilled * mid)) / (1000 * mid))
    assert sum(f["fill_quantity"] for f in fills) == pytest.approx(filled)
    assert sum(f["fill_proceeds"] for f in fills) == pytest.approx(proceeds)
    assert summ["n_insufficient_depth_events"] == sum(c["insufficient_visible_depth"] for c in ch) > 0


def test_selling_little_does_not_look_cheap():
    class SellOne(Strategy):
        def decide(self, obs):
            return 1 if obs.decision_index == 0 else 0
    ob, t = full_day(seed=3)
    s1 = run_trajectory(ob, t, 40000.0, 1000, 10, 1, 0.0, SellOne())[0]
    assert s1["total_unfilled"] == 999 and s1["completion_rate"] == pytest.approx(0.001)
    assert s1["is_parent_bps"] == pytest.approx(
        1e4 * (1000 * s1["arrival_mid"] - (s1["total_proceeds"] + 999 * s1["terminal_mid"])) / (1000 * s1["arrival_mid"]))


def test_exhausting_vs_beyond_best_and_book_seen_by_strategy():
    ob, t = flat_day([100] * 10)
    class Q(Strategy):
        plan = [100, 150, 50, 0]
        def decide(self, obs):
            return min(self.plan[min(obs.decision_index, 3)], obs.remaining)
    _, ch, fills, levels = run_trajectory(ob, t, 40000.0, 1000, 4, 1, 0.0, Q())
    c = {r["decision_index"]: r for r in ch}
    assert c[0]["best_bid_exhausted"] and not c[0]["executed_beyond_best_bid"]      # exactly the best size
    assert c[1]["best_bid_exhausted"] and c[1]["executed_beyond_best_bid"] and c[1]["shares_beyond_best_bid"] == 50
    assert not c[2]["best_bid_exhausted"] and not c[2]["executed_beyond_best_bid"]
    assert c[3]["levels_touched"] == 0 and not c[3]["best_bid_exhausted"]
    assert [f["fill_level"] for f in fills if f["decision_index"] == 1] == [1, 2]
    lv0 = [l for l in levels if l["decision_index"] == 0]
    assert len(lv0) == 10 and lv0[0]["quantity"] == 100 and lv0[0]["price"] == pytest.approx(100.0)


def test_book_levels_record_simulated_not_historical_book():
    ob, t = flat_day([100] * 10)
    _, ch, _, levels = run_trajectory(ob, t, 40000.0, 300, 3, 1, 1.0, TWAP())
    k1 = [l for l in levels if l["decision_index"] == 1]                       # after a 100-share child at rho=1
    assert k1[0]["price"] == pytest.approx(99.99) and k1[0]["historical_quantity"] == 100
    assert ch[1]["best_bid_price"] == pytest.approx(99.99)                      # simulated, not historical, best bid


def test_aggregates_paired_comparison_and_bootstrap():
    register("_twap_clone")(type("TwapClone", (TWAP,), {}))            # identical behaviour to TWAP
    cfg = {"experiment_id": "t", "N": [800, 1500], "T": [10], "dt": [1], "rho": [0.0], "start_every": 1800.0,
           "strategies": [{"name": "twap"}, {"name": "immediate"}, {"name": "_twap_clone"}]}
    tables, rep = run_experiment(OB, TIMES, cfg)
    traj = tables["trajectories"]
    agg = aggregate_metrics(traj)
    assert set(agg.strategy_name) == {"twap", "immediate", "_twap_clone"} and (agg.n_trajectories == 12).all()
    assert {"is_parent_bps_p90", "is_parent_bps_p5", "full_completion_pct", "mean_completion_rate"} <= set(agg.columns)
    pc = paired_comparisons(traj, block_length=3, n_boot=500)
    clone = pc[(pc.strategy_name == "_twap_clone") & (pc.metric == "is_parent_bps")]
    assert (clone.mean_delta_bps == 0).all() and (clone.pct_ties == 100).all()   # identical windows -> zero delta
    assert (pc.n_pairs == 12).all()
    lo, hi = block_bootstrap_mean(np.arange(100.0), block_length=10, n_boot=500, seed=1)
    assert lo < 49.5 < hi and (lo, hi) == block_bootstrap_mean(np.arange(100.0), block_length=10, n_boot=500, seed=1)
    del STRATEGIES["_twap_clone"]


def test_plots_regenerate_from_saved_csvs_only(tmp_path):
    cfg = {"experiment_id": "t", "N": [800, 1200], "T": [10], "dt": [1], "rho": [0.0, 0.5], "start_every": 3600.0,
           "strategies": [{"name": "twap"}, {"name": "immediate"}], "bootstrap": {"block_length": 2}}
    tables, _ = run_experiment(OB, TIMES, cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    tables["trajectories"].to_csv(tmp_path / "trajectories.csv", index=False)
    tables["child_decisions"].to_csv(tmp_path / "child_decisions.csv.gz", index=False, compression="gzip")
    from plot_results import make_plots
    files = make_plots(tmp_path, block_length=2)
    prefixes = {f.split("_")[0] for f in files}
    assert prefixes == {"01", "02", "03", "04", "05"}          # IS vs N, IS dist, paired, IS heatmap, proceeds
    assert all((tmp_path / "plots" / f).stat().st_size > 0 for f in files)
