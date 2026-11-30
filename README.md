# replay_simulator

Sell-side execution against historical LOBSTER limit-order-book data (AAPL, 2012-06-21,
10 levels). There is a single execution simulator, Model B. Its weight ρ sets how much of our
own impact persists, from full replenishment (ρ = 0) to full persistence (ρ = 1).

## Quick start

1. **Get the code and the data** (the data is a 7 MB zip in the repo):

   ```
   git clone https://github.com/BaristaBandits/replay_simulator.git
   cd replay_simulator
   cd data/raw/lobster/aapl_2012-06-21 && unzip -o aapl_10.zip && cd -
   ```

   The repo is private. In Colab, clone with a token:
   `!git clone https://<TOKEN>@github.com/BaristaBandits/replay_simulator.git`, then `%cd replay_simulator`.

2. **Install and run the tests:**

   ```
   pip install -r requirements.txt
   python -m pytest -q
   ```

3. **Run an experiment.** Edit or copy a JSON file in `configs/`, then:

   ```
   python run_experiment.py --config configs/smoke_T10_dt1.json        # small (67 windows)
   python run_experiment.py --config configs/initial_T10_dt1.json      # full 331 windows
   ```

   Results go to `outputs/experiments/<experiment_id>/`: CSVs, `plots/` and `REPORT.md`.

4. **Regenerate or display the plots** from the saved CSVs, without rerunning the simulation:

   ```
   python plot_results.py outputs/experiments/<experiment_id>          # save PNGs
   python plot_results.py outputs/experiments/<experiment_id> --show   # also display (needs a display)
   ```

   In a notebook: `from plot_results import make_plots; make_plots("outputs/experiments/<id>", show=True)`.

5. **Add your own strategy.** Subclass `Strategy` and decorate it with `@register("my_algo")`, then add
   `{"name": "my_algo", ...}` to a config's `strategies`. See "Adding your own strategy" below.

6. **Quick environment check** (one TWAP through Model B; `--rho 0` is full replenishment):

   ```
   python run_first_checks.py --message data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_message_10.csv \
       --orderbook data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv \
       --parent-quantity 1000 --duration 60 --interval 5 --rho 0
   ```

## Data

The original LOBSTER AAPL sample archive is committed as
`data/raw/lobster/aapl_2012-06-21/aapl_10.zip` (7 MB). The extracted CSVs (110 MB) are
git-ignored. After cloning, extract them:

```
cd data/raw/lobster/aapl_2012-06-21 && unzip -o aapl_10.zip
```

Source: https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip
(subject to LOBSTER's terms of use).

This gives `AAPL_2012-06-21_34200000_57600000_{message,orderbook}_10.csv`.

## Install and test

```
pip install -r requirements.txt
python -m pytest -q
```

## Code

| Module | Contents |
|---|---|
| `lobster_replay/data.py` | `load_lobster`: reads the message and orderbook files and checks that rows, columns and timestamps align |
| `lobster_replay/book.py` | `OrderBook`, `book_from_row`: the 10-level book in dollars, with empty levels dropped and price priority checked |
| `lobster_replay/execution.py` | `sweep_sell`: price-priority market sell against an `OrderBook` (fills, proceeds, levels touched, shares beyond the best bid) |
| `lobster_replay/simulation.py` | `latest_snapshot_index`: book = last snapshot at or before t. `starting_times`: once per minute 10:00–15:30 |
| `lobster_replay/impact.py` | `ShadowBook`: persistent shadow book on absolute price keys, with 10-level observability handling |
| `lobster_replay/twap_sweep.py` | **Model B**: `RhoChildBook` (executable book and child execution) and `run_child_orders` (driver over historical snapshots) |
| `lobster_replay/strategies.py`, `lobster_replay/runner.py`, `run_experiment.py` | Strategy interface (TWAP, immediate, template) and batch trajectory runner |
| `run_first_checks.py` | Loads the data, sweeps the first snapshot, and optionally runs a TWAP smoke test through Model B (`--rho`, default 0) |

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

## Outputs

Generated files go to `outputs/`, which is git-ignored.
