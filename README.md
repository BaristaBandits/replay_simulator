# replay_simulator

Sell-side execution against historical LOBSTER limit-order-book data (AAPL, 2012-06-21,
10 levels), with two models for how the book responds to our own trades.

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
| `lobster_replay/execution.py` | `sweep_sell`: market sell into the bids by price priority; returns fills, proceeds, levels touched and shares beyond the best bid |
| `lobster_replay/simulation.py` | `latest_snapshot_index`: book = last snapshot at or before t. `starting_times`: once per minute 10:00–15:30. `simulate_twap`: Model A TWAP with implementation shortfall vs the arrival mid |
| `lobster_replay/impact.py` | `ShadowBook`: Model B persistent shadow book on absolute price keys, with 10-level observability handling |
| `lobster_replay/twap_sweep.py` | `RhoChildBook`, `run_child_orders`: Model B for a sequence of child orders |
| `run_first_checks.py` | Loads the data, sweeps the first snapshot, and optionally runs a Model A TWAP smoke test |

## The two execution models

**Model A — full replenishment.**
- Every child order sells into the latest historical snapshot at its decision time.
- Earlier hypothetical trades never affect later books.

```python
from lobster_replay import load_lobster, simulate_twap
d = load_lobster(msg_path, ob_path)
res = simulate_twap(d, parent_quantity=1000, start_time=36000, duration_seconds=60, interval_seconds=5)
res.summary()
```

**Model B — persistent impact, with weight ρ ∈ [0, 1].**
- A fully persistent shadow book P evolves with the history, keyed by absolute price:
  - P₀ = max(0, H₀ − f₀);
  - P_k = max(0, P_{k−1} + H_k − H_{k−1}).
- A child sells into S = (1 − ρ)H + ρP, and its fills are removed from P.
- 10-level window: prices entering the observable range start unaffected; prices leaving it are censored.
- ρ = 0 reproduces Model A, and ρ = 1 is full persistence.

```python
import numpy as np
from lobster_replay import load_lobster, run_child_orders, starting_times
d = load_lobster(msg_path, ob_path)
res = run_child_orders(d.orderbook.to_numpy(np.int64), d.times, starting_times(every=10.0), 100, rho=0.5)
# one (fills [(raw_price, shares)], unfilled, book_used, snapshot_index) per decision
```

Raw LOBSTER prices are dollars × 10,000. Model B uses these raw integer prices as keys.

## Outputs

Generated files go to `outputs/`, which is git-ignored.
