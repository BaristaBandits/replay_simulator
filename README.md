# replay_simulator

**Research objective.** Sell-side optimal execution of a parent order (N = 800–1500 AAPL shares, T = 10 s, one child
decision per second) against historical limit-order-book data, for AA228/CS238. We (i) build a historical-replay
simulator with a tunable market-impact persistence ρ ∈ [0, 1], (ii) forecast the proceeds of selling q shares h seconds
ahead (joint proceeds and a liquidity-only depth-cost target, with persistence as the base), and (iii) use those
forecasts in a model-predictive-control (MPC) execution policy, compared with TWAP, classical baselines, greedy and TWAP
rollout variants, and a perfect-foresight oracle. Evaluation is on two held-out ITCH days (2019-10-30, 2020-01-30) and an
out-of-period LOBSTER day (2012-06-21).

## Historical order-book data are NOT distributed with this repository

Raw, rebuilt and processed ITCH/LOBSTER data (order books, message files, per-second snapshots, curves, event
aggregates) are not included. Only code, trained models and aggregated results are committed, and `.gitignore` blocks data files. See [data/README.md](data/README.md) for the expected layout.

## Repository structure

| Path | Contents |
|---|---|
| `lobster_replay/` | Library: LOBSTER loading, book, Model B simulator (`impact.py`, `twap_sweep.py`), strategy interface and trajectory runner, evaluation (block bootstrap), ITCH→LOBSTER rebuilder (`itch.py`), forecasting targets/features/forecasters |
| `fetch_itch.py`, `tools/itch/itch_filter.c` | Stream Nasdaq ITCH 5.0 days and write LOBSTER-format 10-level files |
| `run_phase1.py` | Optional data inspection / EDA / persistence baseline on development days → `outputs/phase1/` |
| `build_forecast_dataset.py`, `build_temporal_dataset.py` | Build per-second book snapshots, execution curves and event aggregates into `data/processed/` |
| `train_proceeds_forecaster.py`, `train_temporal_forecaster.py`, `train_liquidity_forecaster.py` | Train and validate the forecasters → `models/`, `outputs/*_forecaster/` |
| `models/` | Final trained models (`*_train2days` = trained on 2019-01-30 + 2019-03-27, used for all execution experiments) |
| `experiments/oracle/` | Perfect-foresight oracle |
| `experiments/exec_forecast/` | Greedy / TWAP rollout / MPC × (persistence, joint ridge, liquidity ridge); results for 2019-07-30 (validation) and both test days |
| `experiments/baselines/` | Classical baselines, ρ sweep (0.3–1.0), LOBSTER 2012 out-of-period run, figures |
| `paper_results/` | Scripts, tables, figures and `REPORT.md` for the paper (built only from saved results) |
| `outputs/` | Forecaster validation tables/plots, phase-1 EDA, TWAP replay baseline |
| `docs/` | Reports for each forecasting phase |
| `configs/`, `run_experiment.py`, `plot_results.py`, `run_first_checks.py` | Generic JSON-configured replay runner (TWAP/immediate/custom strategies), plots, environment check |
| `tests/`, `experiments/*/test_*.py` | Unit tests (synthetic data only) |

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # no market data required
```

`fetch_itch.py` additionally needs `curl`, `gzip` and a C compiler (`cc`) for `tools/itch/itch_filter.c`.

## Dataset sources and expected format

| Data | Source | Location |
|---|---|---|
| AAPL 2019-01-30, 2019-03-27, 2019-07-30 (development), 2019-10-30, 2020-01-30 (test) | Nasdaq TotalView-ITCH 5.0, free files at https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/ (subject to Nasdaq's terms). Each day is 3.5–5.6 GB to download. | `data/raw/itch/aapl/AAPL_<date>_34200000_57600000_{message,orderbook}_10.csv.gz` |
| AAPL 2012-06-21, 10 levels | LOBSTER free sample: https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip (subject to LOBSTER's terms) | unzip to `data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_{message,orderbook}_10.csv` |

Format (LOBSTER, 10 levels): `message` rows are `time, type, order_id, size, price, direction`; `orderbook` rows are
`ask_p1, ask_s1, bid_p1, bid_s1, …` for 10 levels. Prices are dollars × 10,000; time is seconds after midnight (09:30–16:00).
Only messages that change the visible 10-level book are written, plus hidden executions (type 5) and halts (type 7).

## Reproducing the final experiments

All commands run from the repository root. Saved results for every step are already committed, so
`paper_results/` can be rebuilt without any data (see the last step).

```
# 0. data (see above)
python fetch_itch.py --dates 2019-01-30 2019-03-27 2019-07-30 2019-10-30 2020-01-30

# 1. processed development-day inputs (development days only; test days are never used for training)
python build_forecast_dataset.py
python build_temporal_dataset.py
python run_phase1.py                       # optional EDA / data checks

# 2. forecasters (order matters: each reuses the previous one's configuration)
python train_proceeds_forecaster.py
python train_temporal_forecaster.py
python train_liquidity_forecaster.py

# 3. execution experiments (replay simulator, T = 10 s, dt = 1 s, 331 windows, N = 800..1500)
python experiments/oracle/run_oracle_experiment.py
python experiments/exec_forecast/run_exec_experiment.py                      # validation day 2019-07-30
python experiments/exec_forecast/run_exec_experiment.py --day 2019-10-30
python experiments/exec_forecast/run_exec_experiment.py --day 2020-01-30
python experiments/baselines/run_baselines.py
python experiments/baselines/run_rho_sweep.py                                # rho = 0.3, 0.5, 0.7, 1.0
python experiments/baselines/run_oos_2012.py                                 # LOBSTER 2012-06-21 (needs the LOBSTER sample)
python experiments/baselines/plot_rho_grid.py && python experiments/baselines/plot_rho_sensitivity.py

# 4. paper tables and figures (reads saved results; some panels use raw data if present)
python paper_results/build_paper_results.py && python paper_results/build_report.py
python paper_results/build_fig_vs_N.py && python paper_results/build_execution_main.py
```

Key results: `paper_results/REPORT.md` (tables), `paper_results/fig_main_*.pdf`, `paper_results/fig_vs_N_*.pdf`,
`experiments/baselines/results_oos_2012/` (LOBSTER). Hyperparameter-search and leave-one-day-out tables are in `outputs/*_forecaster/`.

## Generic replay runner

```
python run_experiment.py --config configs/initial_T10_dt1.json \
    --message <message_10.csv[.gz]> --orderbook <orderbook_10.csv[.gz]>
```

Config JSON: lists for `N`, `T`, `dt`, `rho`, a list of `strategies`, optional `start_*` and `bootstrap`. Results go to
`outputs/experiments/<experiment_id>/` (git-ignored except `baseline_twap_T10_dt1`). Plots can be regenerated with
`python plot_results.py outputs/experiments/<experiment_id>`.

## The execution model (Model B)

| Symbol | Meaning |
|---|---|
| H_k | Latest historical LOBSTER bid book. All snapshots with time ≤ the decision time are applied. |
| P_k | Persistent shadow book. It evolves with history by P_k = max(0, P_{k−1} + H_k − H_{k−1}), keyed by absolute price. Prices entering the 10-level window start unaffected; prices leaving it are censored. |
| S_k | Executable book, S_k = (1 − ρ) H_k + ρ P_k, rebuilt from H and P at every child decision. |

- A child order sells into S_k by price priority.
- Its fills are subtracted from P only; H is never modified by our trades.
- If no new snapshot arrives before the next decision, H and P are unchanged apart from that subtraction.
- **ρ = 0: full replenishment.** Every child sees the untouched latest historical book. The tests check this against an independent historical-reset reference.
- **ρ = 1: full persistence.** Every child sees the shadow book P.

```python
import numpy as np
from lobster_replay import load_lobster, run_child_orders, starting_times
d = load_lobster(msg_path, ob_path)
res = run_child_orders(d.orderbook.to_numpy(np.int64), d.times, starting_times(every=10.0), 100, rho=0.0)
# one (fills [(raw_price, shares)], unfilled, book_used, snapshot_index) per decision
```

Raw LOBSTER prices are dollars × 10,000; Model B uses these raw integer prices as keys.

TWAP smoke test:

```
python run_first_checks.py --message <message_10.csv> --orderbook <orderbook_10.csv> --parent-quantity 1000 --duration 60 --interval 5 --rho 0
```

## Running trading strategies

| Piece | Location / behaviour |
|---|---|
| Strategy interface | `lobster_replay/strategies.py` |
| Runner | `lobster_replay/runner.py`, command line `run_experiment.py` |
| One trajectory | One parent sell of N shares from one starting window. Decisions at start + k·dt for k = 0 … T/dt − 1: exactly T/dt decisions, none at start + T. |
| Fresh state | A new Model B book and a freshly reset strategy for every trajectory. |
| Residual inventory | Recorded at the deadline, not liquidated, and valued at the historical mid at start + T. |
| Starting windows | `starting_times()`: 10:00–15:30 every 60 s, 331 candidates. Validated once (snapshot at or before the start, data through start + max T). The same valid starts are used for every strategy and configuration. |

**Built-in strategies**
- `twap`: fixed equal slices; the remainder goes to the first slices; unfilled shares are not carried forward.
- `immediate`: sells all remaining inventory at every decision.
- `example_template`: a copyable example.

**Run an experiment** (outputs go to `outputs/experiments/<experiment_id>/`; files listed below):

```
python run_experiment.py --config configs/initial_T10_dt1.json
```

The config is JSON: lists for `N`, `T`, `dt` and `rho`, a list of `strategies` (`{"name": ..., **params}`), and optionally `experiment_id`, `start_first`, `start_last`, `start_every` and `bootstrap` (`block_length`, `n_boot`, `seed`). Change these without touching the simulation code.

### Evaluation, logging and plots

`run_experiment.py` writes `outputs/experiments/<experiment_id>/` (the id comes from the config,
`--experiment-id` or the config file name):

| File | Contents |
|---|---|
| `trajectories.csv` | One row per parent order: completion, proceeds, IS_exec, IS_parent, beyond-best shares, levels touched, counts of exhausting / beyond-best / insufficient-depth children, arrival and terminal mid |
| `child_decisions.csv.gz` | One row per decision: the simulated book the strategy saw, request, fill, flags |
| `fills.csv.gz` | One row per price level traded |
| `book_levels.csv.gz` | Simulated top-10 bid book (with the historical quantity at each price) at every decision |
| `aggregate_metrics.csv` | Mean, median, std, p5, p95 and p90 across windows per (strategy, ρ, N, T, Δt) |
| `paired_comparisons.csv` | Each strategy − TWAP on identical windows: mean and median Δ, % windows won, Δ completion, moving-block-bootstrap 95% CI (`bootstrap.block_length` in the config) |
| `plots/`, `REPORT.md` | Plots and a summary report |

**Metrics**
- IS_exec = 10,000·(arrival_mid − avg execution price)/arrival_mid, on filled shares only.
- IS_parent = 10,000·[N·arrival_mid − (proceeds + unfilled·terminal_mid)]/(N·arrival_mid).
- terminal_mid is the historical mid at the snapshot ≤ start + T. It is used for evaluation only and is never shown to the strategy.
- *Exhausting* the best bid (taking all of it) is reported separately from *executing beyond* it (trading at ≥ 2 prices).

The starting windows come from one trading day and are dependent, so the CI covers that day only.

**Regenerate or display plots** from the saved CSVs (no simulation):

```
python plot_results.py outputs/experiments/<experiment_id>          # save PNGs to plots/
python plot_results.py outputs/experiments/<experiment_id> --show   # also display them (e.g. in VS Code)
```

For your own plots, load the CSVs with pandas, or use `lobster_replay.evaluation`
(`aggregate_metrics`, `paired_comparisons`, `paired_deltas`).

### Adding your own strategy

```python
from lobster_replay.strategies import Strategy, register

@register("my_algo")
class MyAlgo(Strategy):
    def __init__(self, aggressiveness=1.0):          # parameters from the JSON config
        self.aggressiveness = aggressiveness

    def reset(self, parent_quantity, n_decisions):   # called before every trajectory
        super().reset(parent_quantity, n_decisions)

    def decide(self, obs):                            # obs: lobster_replay.strategies.Observation
        return min(obs.remaining, int(self.aggressiveness * obs.best_bid_size))
```

Then add `{"name": "my_algo", "aggressiveness": 0.5}` to the config's `strategies`. The class must
be imported before the run, so define it in `lobster_replay/strategies.py`, or import your module
in `run_experiment.py` or your notebook.

**What `decide` receives (`Observation`)**

| Fields | Meaning |
|---|---|
| `time`, `decision_index`, `n_decisions`, `elapsed`, `time_remaining` | Timing |
| `parent_quantity`, `remaining` | Inventory |
| `bid_prices`, `bid_sizes` | The simulated executable bid book |
| `best_bid`, `best_bid_size`, `depth5`, `depth10` | Simulated bid-side summaries |
| `ask_prices`, `ask_sizes`, `best_ask` | Historical ask side |
| `mid`, `spread` | Simulated best bid with the historical ask |
| `last_execution` | The previous child's result |

It contains no future data. `decide` must return an integer between 0 and `remaining`.

