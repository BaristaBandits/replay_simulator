"""
Evaluation of saved experiment results (pandas only; no simulator needed).

aggregate_metrics   per (strategy, rho, N, T, dt) distribution statistics across starting windows
paired_comparisons  each non-TWAP strategy vs TWAP on identical windows (same pair_id), with a
                    moving-block bootstrap confidence interval. The starting windows come from ONE
                    trading day and overlap in market conditions, so they are dependent samples,
                    not independent trading days; the block bootstrap resamples contiguous runs of
                    windows (block length configurable) to respect that dependence.
"""
import numpy as np
import pandas as pd

KEYS = ["strategy_name", "rho", "N", "T", "dt"]
DIST_METRICS = ["is_parent_bps", "is_exec_bps", "completion_rate", "shares_beyond_best_bid",
                "avg_levels_touched", "mid_move_bps"]


def aggregate_metrics(traj):
    rows = []
    for key, g in traj.groupby(KEYS, sort=True):
        r = dict(zip(KEYS, key))
        r["n_trajectories"] = len(g)
        for m in DIST_METRICS:
            x = g[m].dropna().to_numpy(float)
            r.update({f"{m}_mean": x.mean() if len(x) else np.nan, f"{m}_median": np.median(x) if len(x) else np.nan,
                      f"{m}_std": x.std(ddof=1) if len(x) > 1 else np.nan,
                      f"{m}_p5": np.quantile(x, 0.05) if len(x) else np.nan,
                      f"{m}_p95": np.quantile(x, 0.95) if len(x) else np.nan})
        for m in ("is_parent_bps", "is_exec_bps"):
            x = g[m].dropna().to_numpy(float)
            r[f"{m}_p90"] = np.quantile(x, 0.90) if len(x) else np.nan
        dec = max(int(g.n_children_traded.sum()), 1)              # rates per child order that traded
        r.update({"full_completion_pct": 100 * g.fully_completed.mean(),
                  "mean_completion_rate": g.completion_rate.mean(),
                  "mean_unfilled_shares": g.total_unfilled.mean(),
                  "best_bid_exhaustion_freq": g.n_children_exhausting_best_bid.sum() / dec,
                  "beyond_best_execution_freq": g.n_children_beyond_best_bid.sum() / dec,
                  "insufficient_depth_freq": g.n_insufficient_depth_events.sum() / dec})
        rows.append(r)
    return pd.DataFrame(rows)


def block_bootstrap_mean(x, block_length=10, n_boot=2000, seed=0, level=0.95):
    """Moving-block bootstrap CI for the mean of a time-ordered series."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    L = max(1, min(int(block_length), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_comparisons(traj, baseline="twap", block_length=10, n_boot=2000, seed=0):
    base = traj[traj.strategy_name == baseline].set_index("pair_id")
    rows = []
    if base.empty:
        return pd.DataFrame(rows)
    for (s, rho, N, T, dt), g in traj[traj.strategy_name != baseline].groupby(KEYS):
        g = g.set_index("pair_id")
        common = g.index.intersection(base.index)
        a, b = g.loc[common].sort_values("starting_time"), base.loc[common]
        b = b.loc[a.index]
        for m in ("is_parent_bps", "is_exec_bps"):
            d = (a[m] - b[m]).to_numpy(float)                       # negative = improvement over TWAP
            ok = np.isfinite(d)
            lo, hi = block_bootstrap_mean(d[ok], block_length, n_boot, seed)
            rows.append({"strategy_name": s, "baseline": baseline, "rho": rho, "N": N, "T": T, "dt": dt,
                         "metric": m, "n_pairs": int(ok.sum()), "mean_delta_bps": d[ok].mean() if ok.any() else np.nan,
                         "median_delta_bps": np.median(d[ok]) if ok.any() else np.nan,
                         "ci95_low": lo, "ci95_high": hi, "pct_windows_strategy_wins": 100 * (d[ok] < 0).mean(),
                         "pct_ties": 100 * (d[ok] == 0).mean(),
                         "delta_completion_rate": (a.completion_rate - b.completion_rate).mean(),
                         "block_length": block_length, "n_boot": n_boot})
    return pd.DataFrame(rows)


def paired_deltas(traj, baseline="twap", metric="is_parent_bps"):
    """Per-window deltas (strategy - baseline) for plotting."""
    base = traj[traj.strategy_name == baseline].set_index("pair_id")[metric]
    other = traj[traj.strategy_name != baseline].copy()
    other["delta"] = other[metric].to_numpy() - base.reindex(other.pair_id).to_numpy()
    return other.dropna(subset=["delta"])
