"""
Batch experiment runner (Model B) with evaluation, logging and plots.

Usage:
  python run_experiment.py --config configs/initial_T10_dt1.json [--experiment-id NAME] [--no-plots]

Writes outputs/experiments/<experiment_id>/:
  config.json, starts.json, trajectories.csv, child_decisions.csv.gz, fills.csv.gz,
  book_levels.csv.gz, aggregate_metrics.csv, paired_comparisons.csv, plots/*.png, REPORT.md
Plots can be regenerated from the saved CSVs with plot_results.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from lobster_replay.data import load_lobster
from lobster_replay.evaluation import aggregate_metrics, paired_comparisons
from lobster_replay.runner import run_experiment

DATA = "data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_"


def write_report(out, cfg, starts, tables, agg, pc, plots, runtime):
    t, ch = tables["trajectories"], tables["child_decisions"]
    L = cfg.get("bootstrap", {}).get("block_length", 10)
    lines = [f"# Experiment `{cfg['experiment_id']}`", "",
             "Model B execution simulator, LOBSTER AAPL 2012-06-21 (10 levels).", "",
             "## Configuration", "", "```json", json.dumps({k: v for k, v in cfg.items()}, indent=2), "```", "",
             "## Starting windows", "",
             f"{starts['n_candidates']} candidates, **{starts['n_valid']} valid**, {len(starts['excluded'])} excluded. "
             "The same valid windows are used for every strategy and configuration."]
    lines += [f"- excluded {e['start']:.0f}: {e['reason']}" for e in starts["excluded"]]
    lines += ["", f"**{len(t):,} trajectories**, **{len(ch):,} child decisions**, {len(tables['fills']):,} fills, "
                  f"runtime {runtime:.0f} s.", "",
              "## Metric definitions", "",
              "- IS_exec = 10,000 × (arrival_mid − average execution price) / arrival_mid (filled shares only).",
              "- IS_parent = 10,000 × [N·arrival_mid − (proceeds + unfilled·terminal_mid)] / (N·arrival_mid); "
              "residual inventory is valued at the historical mid at the snapshot ≤ start + T (evaluation only, "
              "never visible to the strategy).",
              "- *Exhausts best bid*: the child took the whole simulated best-bid quantity. *Executes beyond best*: "
              "the child traded at ≥ 2 prices. A child of exactly the best-bid size exhausts without going beyond.",
              "- *Insufficient visible depth*: the child requested more than the simulated visible bid depth.",
              "- Exhaustion, beyond-best and insufficient-depth rates are per child order that traded (decisions "
              "with zero quantity are excluded).", "",
              "## Aggregate results (across starting windows)", "",
              "| strategy | ρ | N | T | Δt | n | mean IS_parent (bps) | median | p90 | mean IS_exec (bps) | full completion % | "
              "mean completion | exhausts best % | beyond best % | mean levels |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {r.strategy_name} | {r.rho} | {r.N} | {r['T']} | {r["dt"]} | {r.n_trajectories} | "
                     f"{r.is_parent_bps_mean:.3f} | {r.is_parent_bps_median:.3f} | {r.is_parent_bps_p90:.3f} | "
                     f"{r.is_exec_bps_mean:.3f} | {r.full_completion_pct:.1f} | {r.mean_completion_rate:.4f} | "
                     f"{100 * r.best_bid_exhaustion_freq:.1f} | {100 * r.beyond_best_execution_freq:.1f} | "
                     f"{r.avg_levels_touched_mean:.2f} |")
    lines += ["", "## Paired comparison vs TWAP (parent IS, identical windows)", ""]
    if pc.empty:
        lines.append("No TWAP baseline in this experiment.")
    else:
        lines += [f"Δ = IS_strategy − IS_TWAP (negative = cheaper than TWAP). 95% CI from a moving-block bootstrap "
                  f"over time-ordered windows, block length {L} windows. The windows are {starts['n_valid']} "
                  "overlapping intraday samples from **one trading day**, not independent trading days; the CI "
                  "describes this day only.", "",
                  "| strategy | ρ | N | T | Δt | pairs | mean Δ (bps) | median Δ | 95% CI | % windows strategy wins | Δ completion |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in pc[pc.metric == "is_parent_bps"].iterrows():
            lines.append(f"| {r.strategy_name} | {r.rho} | {r.N} | {r['T']} | {r["dt"]} | {r.n_pairs} | {r.mean_delta_bps:+.3f} | "
                         f"{r.median_delta_bps:+.3f} | [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] | "
                         f"{r.pct_windows_strategy_wins:.1f} | {r.delta_completion_rate:+.4f} |")
    lines += ["", "## Files", "",
              "- `trajectories.csv`: one row per parent order", "- `child_decisions.csv.gz`: one row per child decision",
              "- `fills.csv.gz`: one row per price level traded", "- `book_levels.csv.gz`: simulated bid book seen at each decision",
              "- `aggregate_metrics.csv`, `paired_comparisons.csv`, `starts.json`, `config.json`",
              "- `plots/`: " + ", ".join(plots), "",
              "## Reproduce", "", "```", f"python run_experiment.py --config <config.json>   # experiment_id = {cfg['experiment_id']}",
              f"python plot_results.py {out} [--show]", "```"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--message", default=DATA + "message_10.csv")
    ap.add_argument("--orderbook", default=DATA + "orderbook_10.csv")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    cfg["experiment_id"] = a.experiment_id or cfg.get("experiment_id") or Path(a.config).stem
    boot = cfg.setdefault("bootstrap", {"block_length": 10, "n_boot": 2000, "seed": 0})
    out = Path("outputs/experiments") / cfg["experiment_id"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_lobster(a.message, a.orderbook, n_levels=10)
    tables, starts = run_experiment(d.orderbook.to_numpy(np.int64), d.times, cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "starts.json").write_text(json.dumps(starts, indent=2))
    tables["trajectories"].to_csv(out / "trajectories.csv", index=False)
    for name in ("child_decisions", "fills", "book_levels"):
        tables[name].to_csv(out / f"{name}.csv.gz", index=False, compression="gzip")
    agg = aggregate_metrics(tables["trajectories"])
    agg.to_csv(out / "aggregate_metrics.csv", index=False)
    pc = paired_comparisons(tables["trajectories"], block_length=boot.get("block_length", 10),
                            n_boot=boot.get("n_boot", 2000), seed=boot.get("seed", 0))
    pc.to_csv(out / "paired_comparisons.csv", index=False)
    plots = []
    if not a.no_plots:
        from plot_results import make_plots
        plots = make_plots(out, block_length=boot.get("block_length", 10))
    write_report(out, cfg, starts, tables, agg, pc, plots, time.time() - t0)
    print(f"starting windows: {starts['n_candidates']} candidates, {starts['n_valid']} valid, {len(starts['excluded'])} excluded")
    print(f"{len(tables['trajectories']):,} trajectories, {len(tables['child_decisions']):,} child decisions, "
          f"{len(tables['fills']):,} fills -> {out}")


if __name__ == "__main__":
    main()
