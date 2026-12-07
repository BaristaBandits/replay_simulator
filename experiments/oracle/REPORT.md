# Perfect-foresight oracle vs TWAP (ρ = 0)

> **The oracle is a non-causal benchmark, not a strategy.** It chooses its schedule after seeing every
> decision snapshot of the 10-second window. No real algorithm can do this. Its advantage over TWAP is
> an upper bound on what any schedule could gain on these decision times, under ρ = 0.

Reproduce:
```
python experiments/oracle/run_oracle_experiment.py          # ~2.3 min, ~1.8 GB RAM
python experiments/oracle/run_oracle_experiment.py --plots-only
python -m pytest -q experiments/oracle/test_oracle.py       # 77 verification tests
```

## Setup

| | |
|---|---|
| Days | 2019-01-30, 2019-03-27, 2019-07-30 (development days only; the test days are never loaded) |
| Parent order | sell N = 800, 900, …, 1,500 shares |
| Horizon, decisions | T = 10 s, Δt = 1 s, so decisions at start + 0 … 9 s |
| Starting windows | every 60 s from 10:00 to 15:30: 331 per day, all valid |
| ρ | 0 |
| Simulator | the existing `runner.run_trajectory`, unchanged. TWAP is `strategies.TWAP`, unchanged |

**Identical windows and timestamps.** TWAP and the oracle use the same starting windows and decision
timestamps. A check confirms all decision times are equal.

**The oracle as a strategy.** The oracle is a fixed-schedule `Strategy` subclass (`OracleSchedule`) that
the simulator executes like any other strategy. The runner enforces the usual constraints: integer
non-negative children, no more than the remaining inventory, decisions only before the deadline, and
fills only against visible depth.

## Algorithm (`oracle.py`)

**Why the problem separates.** At ρ = 0 the simulator's executable book is the untouched historical
book H_k at each decision, because our trades reduce only the shadow book, which has weight ρ = 0. So
child k's proceeds f_k(q) depend only on q_k:
* f_k is concave: it is the sum of the q best bid share prices.
* Maximising Σ f_k(q_k) subject to Σ q_k ≤ N is a separable concave allocation.

**The algorithm:**
1. Pool every (price, size, decision) from the visible 10 levels of the 10 decision books.
2. Sort the pool by price, descending. Break ties by the earlier decision, then the better level.
3. Take the top N shares.
4. q_k is the number of shares taken from decision k.

Within one book, the shares taken are always a price prefix. So the simulator's price-priority sweep
of q_k realises exactly the planned fills.

**Two consequences of how the simulator works:**
* If no new snapshot arrives between two decisions, both see the same book, and the oracle (like TWAP)
  can sell into it twice.
* If the window's total visible depth were below N, the oracle would sell all of it and be reported as
  incomplete. That never happened in this data.

## Verification

| Check | Result |
|---|---|
| **Synthetic, tiny.** Greedy vs exhaustive enumeration vs DP (40 random problems × 6 values of N, including N > depth) | identical optimum every time |
| **Synthetic, larger.** Greedy vs DP (10 decisions × 0–10 levels, many cross-decision price ties) | identical optimum every time |
| **Synthetic replay** through `run_trajectory` (15 random days × 4 values of N) | realised proceeds = plan; no unfilled child; oracle ≥ TWAP when both complete; oracle fills ≥ TWAP fills |
| **Real data.** Realised oracle proceeds − planned objective, 7,944 trajectories | max \|difference\| $1.2e-10 |
| **Real data.** Oracle children with unfilled shares, or non-integer children | 0 |
| **Real data.** Windows where the oracle earned less than TWAP, both complete | 0 (minimum difference −$9e-11, floating-point rounding) |

## Results

**Completion.** Every one of the 7,944 TWAP and 7,944 oracle orders completed fully, so all comparisons
below are between orders that sold exactly N shares. `results/incomplete_windows.csv` exists but is
empty.

**All three days pooled, 993 windows per N.** The 95 % CI is a moving-block bootstrap with blocks of 10
windows.

| N | TWAP proceeds | Oracle proceeds | Extra $ mean (median, p90) | Extra bps mean [95 % CI] (median, p90) | IS TWAP | IS oracle | Oracle strictly better |
|---|---|---|---|---|---|---|---|
| 800 | $149,343 | $149,358 | 15.5 (12.2, 31.4) | **1.07** [0.97, 1.17] (0.80, 2.15) | 0.51 | −0.56 | 98.0 % |
| 1,000 | $186,678 | $186,697 | 18.5 (14.6, 38.0) | **1.02** [0.92, 1.12] (0.76, 2.09) | 0.51 | −0.51 | 97.9 % |
| 1,200 | $224,014 | $224,035 | 21.6 (16.8, 44.3) | **0.99** [0.90, 1.09] (0.74, 2.07) | 0.53 | −0.46 | 98.1 % |
| 1,500 | $280,016 | $280,042 | 26.0 (19.7, 53.3) | **0.96** [0.86, 1.05] (0.70, 1.97) | 0.55 | −0.40 | 97.6 % |

* **Extra bps** = 1e4 × (oracle − TWAP proceeds) / (N × arrival mid).
* **IS** = parent implementation shortfall against the arrival mid, in bps (positive = cost). With full
  completion, the parent IS equals the IS on executed shares.

**By day, extra bps at N = 800 → 1,500** (`summary_by_day_N.csv`; plot 1):

| Day | Extra bps | Extra $ |
|---|---|---|
| 2019-01-30 | 1.30 → 1.19 | $17 → $29 |
| 2019-03-27 | 1.28 → 1.15 | $19 → $33 |
| 2019-07-30 | 0.62 → 0.52 | $10 → $16 |

The low-volatility day offers half the room.

### What the advantage consists of

* **It is mostly timing on price moves.** Across windows, the extra proceeds correlate 0.92 with the
  range of the best bid over the 10 decisions. In the 2.2 % of windows where the best bid never moves,
  the oracle gains only 0.01–0.03 bps, from avoiding thin levels. About 2 % of windows are exact ties.
* **It is concentrated.**
  * The oracle trades at only 2.8 (N = 800) to 3.9 (N = 1,500) of the 10 decisions.
  * 61–72 % of its children are zero.
  * The 90th-percentile child is 300–500 shares, against a constant 80–150 for TWAP (plot 5).
  * About 11 % of its volume is in the last second.
* **It walks the book more than TWAP.** 28–38 % of the oracle's shares fill beyond the best bid, against
  6–14 % for TWAP. A deeper level in a high-price snapshot beats the best bid in a low-price one.
* **The bps advantage falls slightly with N.** Larger orders must reach into lower-priced snapshots and
  levels. The dollar advantage still grows roughly linearly.
* **Price moves are equally likely in both directions.** The negative oracle IS (selling above the
  arrival mid on average) comes from picking, after the fact, the highest bids of the window.

## Plots (`plots/`)

1. Mean extra proceeds over TWAP vs N, in $ and bps: per day, pooled, and the pooled CI.
2. Mean total proceeds vs N, per day.
3. Implementation shortfall (parent and executed shares) vs N: TWAP dashed, oracle solid; per day and
   pooled.
4. Completion vs N: % of windows fully completed and mean completion rate.
5. Child-quantity distribution: oracle child sizes per N vs the TWAP slice; active children per window;
   90th-percentile child size; per day and pooled.
6. Per-window distribution of the extra bps, per day and N.
7. Example trajectories (2019-07-30, N = 1,200; the 10th, 50th and 97th percentile of the advantage):
   best bid, average fill prices, best-bid size and 10-level depth, TWAP vs oracle children.
8. TWAP vs oracle against N in one figure:
   * execution price vs arrival mid (bps): per day, plus pooled with a 95 % block-bootstrap band;
   * oracle-minus-TWAP dollars per order: mean, median and 90th percentile.

## Interpretation for the execution algorithms

* **Room above TWAP.** With perfect knowledge of the next 10 s of books, about **1 bp** of arrival
  notional (≈ $15–26 per order) is available above TWAP, at ρ = 0 on these days. About 0.55 bps on the
  quietest day and about 1.2 bps on the other two.
* **Nearly all of it needs foreseeing price moves.** The forecasting phases found those moves essentially
  unpredictable from the book at 1–10 s. Realistic causal algorithms should expect to capture only a
  small fraction of this bound.
* **The bound is specific to ρ = 0.** With ρ > 0, earlier sales deplete later books. The problem no longer
  separates and this greedy oracle is no longer optimal.

## Files

| Path | Contents |
|---|---|
| `oracle.py` | oracle, `OracleSchedule` strategy, DP and brute-force reference solvers |
| `run_oracle_experiment.py` | experiment, metrics, plots |
| `test_oracle.py` | verification |
| `results/trajectories.csv.gz` | simulator summary per trajectory (both strategies) |
| `results/child_decisions.parquet` | per child decision |
| `results/paired_windows.csv.gz` | TWAP and oracle side by side per window |
| `results/summary_by_day_N.csv` | all reported metrics per day and N, plus pooled |
| `results/incomplete_windows.csv` | empty |
| `results/run_meta.json` | configuration, valid windows, verification checks |
