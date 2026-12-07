# Experiment `baseline_twap_T10_dt1`

Model B execution simulator, LOBSTER AAPL 2012-06-21 (10 levels).

## Configuration

```json
{
  "experiment_id": "baseline_twap_T10_dt1",
  "N": [
    800,
    900,
    1000,
    1100,
    1200,
    1300,
    1400,
    1500
  ],
  "T": [
    10
  ],
  "dt": [
    1
  ],
  "rho": [
    0.0
  ],
  "strategies": [
    {
      "name": "twap"
    }
  ],
  "start_first": 36000.0,
  "start_last": 55800.0,
  "start_every": 60.0,
  "bootstrap": {
    "block_length": 10,
    "n_boot": 2000,
    "seed": 0
  }
}
```

## Starting windows

331 candidates, **331 valid**, 0 excluded. The same valid windows are used for every strategy and configuration.

**2,648 trajectories**, **26,480 child decisions**, 46,362 fills, runtime 12 s.

## Metric definitions

- IS_exec = 10,000 × (arrival_mid − average execution price) / arrival_mid (filled shares only).
- IS_parent = 10,000 × [N·arrival_mid − (proceeds + unfilled·terminal_mid)] / (N·arrival_mid); residual inventory is valued at the historical mid at the snapshot ≤ start + T (evaluation only, never visible to the strategy).
- *Exhausts best bid*: the child took the whole simulated best-bid quantity. *Executes beyond best*: the child traded at ≥ 2 prices. A child of exactly the best-bid size exhausts without going beyond.
- *Insufficient visible depth*: the child requested more than the simulated visible bid depth.
- Exhaustion, beyond-best and insufficient-depth rates are per child order that traded (decisions with zero quantity are excluded).

## Aggregate results (across starting windows)

| strategy | ρ | N | T | Δt | n | mean IS_parent (bps) | median | p90 | mean IS_exec (bps) | full completion % | mean completion | exhausts best % | beyond best % | mean levels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twap | 0.0 | 800 | 10 | 1 | 331 | 1.473 | 1.348 | 2.864 | 1.473 | 100.0 | 1.0000 | 27.6 | 27.2 | 1.38 |
| twap | 0.0 | 900 | 10 | 1 | 331 | 1.483 | 1.354 | 2.894 | 1.483 | 100.0 | 1.0000 | 28.1 | 28.0 | 1.40 |
| twap | 0.0 | 1000 | 10 | 1 | 331 | 1.492 | 1.359 | 2.907 | 1.492 | 100.0 | 1.0000 | 63.0 | 28.9 | 1.42 |
| twap | 0.0 | 1100 | 10 | 1 | 331 | 1.520 | 1.396 | 2.979 | 1.520 | 100.0 | 1.0000 | 66.3 | 65.8 | 1.86 |
| twap | 0.0 | 1200 | 10 | 1 | 331 | 1.547 | 1.415 | 3.012 | 1.547 | 100.0 | 1.0000 | 67.3 | 67.0 | 1.92 |
| twap | 0.0 | 1300 | 10 | 1 | 331 | 1.572 | 1.442 | 3.039 | 1.572 | 100.0 | 1.0000 | 68.3 | 68.3 | 1.98 |
| twap | 0.0 | 1400 | 10 | 1 | 331 | 1.595 | 1.464 | 3.062 | 1.595 | 100.0 | 1.0000 | 68.7 | 68.6 | 2.01 |
| twap | 0.0 | 1500 | 10 | 1 | 331 | 1.615 | 1.480 | 3.083 | 1.615 | 100.0 | 1.0000 | 70.7 | 69.0 | 2.05 |

## Paired comparison vs TWAP (parent IS, identical windows)

No TWAP baseline in this experiment.

## Files

- `trajectories.csv`: one row per parent order
- `child_decisions.csv.gz`: one row per child decision
- `fills.csv.gz`: one row per price level traded
- `book_levels.csv.gz`: simulated bid book seen at each decision
- `aggregate_metrics.csv`, `paired_comparisons.csv`, `starts.json`, `config.json`
- `plots/`: 01_is_parent_vs_N_T10_dt1.png, 02_is_parent_distribution_T10_dt1_rho0.0.png, 04_heatmap_is_twap.png, 05_proceeds_vs_N_T10_dt1_rho0.0.png

## Reproduce

```
python run_experiment.py --config <config.json>   # experiment_id = baseline_twap_T10_dt1
python plot_results.py outputs/experiments/baseline_twap_T10_dt1 [--show]
```
