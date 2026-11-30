# LOBSTER AAPL 2012-06-21 (10 levels): bid-side liquidity and impact-persistence study

Diagnostic only. No TWAP, parent-order execution, forecasting or adaptive execution was done,
and N, T and Δt have not been chosen.

**Reproduce** (about 30 s on 4 cores):

```
python run_impact_study.py --workers 4
```

**Code:** `lobster_replay/impact.py` (model) and `run_impact_study.py` (study). Tests are in
`tests/test_impact.py`. `data.py`, `book.py`, `execution.py` and `simulation.py` are unchanged.

## Part 1 — Historical bid liquidity

The sample is uniform in clock time: the book at every 1 s from 09:30:01 to 15:59:59 (23,399
samples), so busy periods don't dominate. All 10 bid levels are occupied in every sample.
Levels are occupied price levels, not tick distances.

| Metric (shares unless noted) | min | p10 | p25 | median | p75 | p90 | max |
|---|---|---|---|---|---|---|---|
| D1 (best-bid size) | 1 | 18 | 100 | 100 | 200 | 300 | 11,475 |
| D2 | 2 | 103 | 156 | 208 | 350 | 621 | 22,430 |
| D3 | 7 | 180 | 256 | 379 | 550 | 972 | 22,559 |
| D5 | 34 | 354 | 463 | 627 | 931 | 1,493 | 22,879 |
| **D10 (10-level depth)** | 172 | **824** | 1,007 | **1,321** | 2,002 | **3,101** | 24,546 |
| Each of levels 1–10 | 1 | 18–20 | 27–100 | 100 | 136–200 | 300 | 7,000–22,344 |
| Spread ($) | 0.01 | 0.08 | 0.11 | **0.15** | 0.19 | 0.23 | 0.89 |
| Price span of the 10 bid levels ($) | 0.09 | 0.15 | 0.18 | 0.22 | 0.27 | 0.33 | 1.83 |

The best bid ranged from $577.45 to $588.13 (median $583.31). The tick is $0.01, so the median
spread is 15 ticks. The book is sparse in price: 10 levels span only about $0.22. Full table:
`historical_liquidity_summary.csv`; per-sample data: `historical_snapshot_depth.csv.gz`.

**Volume terminology (Part 8).**
- **Displayed bid-side volume** means shares resting at the 10 visible bid levels (D10 above).
- **Executed market volume** is a *captured execution proxy* from the message file. The 10-level
  data doesn't guarantee complete market-wide volume.

| Captured execution proxy | Shares | Shares/s | Seller-initiated (resting bid hit) | Buyer-initiated |
|---|---|---|---|---|
| Visible executions (type 4) | 1,845,964 | 78.9 | 991,726 | 854,238 |
| Hidden executions (type 5), reported separately | 1,004,176 | 42.9 | 544,078 | 460,098 |

## Parts 2–3 — Model and exploratory shocks

**Shock sizes.** The median D10 is 1,321 shares, so:

**Q = 66, 132, 330, 660 shares** (5%, 10%, 25% and 50% of the median D10).

These are diagnostic sizes only. Probe quantities for the cost curves are 2–100% of the median
D10: 26, 66, 132, 198, 330, 462, 660, 991 and 1,321 shares.

**Model.** One marketable sell of Q is swept against the initial historical bid book H₀,
recording the fills f₀(p) at each absolute price.

| Step | Definition |
|---|---|
| Immediate post-trade book, **identical for all ρ** | P₀ = max(0, H₀ − f₀) |
| Fully persistent shadow book, k ≥ 1 | P_k = max(0, P_{k−1} + H_k − H_{k−1}) |
| Simulated book, k ≥ 1 | S_k^ρ = (1−ρ)H_k + ρP_k |

- **Starts:** 331 starting times, once per minute from 10:00 to 15:30.
- **Tracking:** every subsequent historical snapshot for 60 s (about 940 snapshots per start on average).
- **Bins:** the book state at each bin's right edge.

**Initial fills.**
- Q = 66 and Q = 132 always fill completely.
- Q = 330 is short of visible depth at 0.3% of starts.
- Q = 660 is short at 1.8% of starts (mean 3.2 shares unfilled; it can consume all 10 levels).
- Mean share of visible depth consumed: 5% (Q = 66), 10% (132), 26% (330) and 50% (660).
  See `initial_shocks.csv`, which includes fills by price.

## Parts 4–5 — How liquidity evolves under each ρ

### Total-depth deficit

Historical minus simulated total visible depth, as % of historical. Median across 331 starts;
p25–p75 bands are in `figures/3_recovery_total_depth.png`.

| Q | ρ | immediate | 0–0.1 s | 0.5–1 s | 1–2 s | 2–5 s | 5–10 s | 10–30 s | 30–60 s |
|---|---|---|---|---|---|---|---|---|---|
| 66 | 1.0 | 5.0 | 5.0 | 4.3 | 3.5 | 0.9 | 0 | 0 | 0 |
| 132 | 1.0 | 10.1 | 9.9 | 8.2 | 6.6 | 2.7 | 0 | 0 | 0 |
| 330 | 0.25 / 0.5 / 0.75 / 1.0 | 25.2 | 8.6 / 15.6 / 20.6 / 24.9 | 5.6 / 10.8 / 16.0 / 21.2 | 4.2 / 8.4 / 12.6 / 16.7 | 2.7 / 5.4 / 8.1 / 10.8 | 1.4 / 2.9 / 4.3 / 5.7 | 0 | 0 |
| 660 | 0.25 / 0.5 / 0.75 / 1.0 | 50.5 | 17.1 / 30.9 / 41.3 / 50.0 | 11.6 / 22.9 / 33.6 / 43.6 | 8.8 / 17.5 / 26.3 / 35.0 | 5.8 / 11.7 / 17.5 / 23.3 | 4.3 / 8.6 / 12.9 / 17.1 | 0 | 0 |

**ρ = 1 means** (heavier tails; p75 bands in the figure):

| Q | 2–5 s | 5–10 s | 10–30 s | 30–60 s |
|---|---|---|---|---|
| 66 | 2.4% | 1.7% | 0.5% | 0.1% |
| 132 | 4.9% | 3.4% | 1.0% | 0.3% |
| 330 | 12.8% | 8.6% | 2.6% | 0.6% |
| 660 | 26.1% | 18.0% | 5.6% | 1.3% |

**What this shows.**

1. **ρ = 0** returns to the historical book at the first subsequent snapshot. The initial impact
   is common to all ρ, as required. In 43% of starts no new snapshot arrives within 0.1 s, so
   the 0–0.1 s bin can still show the immediate book; that is why the mean mid moves slightly
   even for ρ < 1 there.
2. **Intermediate ρ is an exact linear scaling.** S^ρ = H − ρ(H − P), so the deficit at
   intermediate ρ is exactly ρ × the ρ = 1 deficit from the first snapshot on. ρ is a fixed
   weight, not a per-step decay; this is tested.
3. **Even ρ = 1 recovers within about 10–30 s.**
   - Under the stated recursion, the deficit at a price follows D_k = min(H_k, D_{k−1}). It
     shrinks only when the historical queue at that price drops below it.
   - AAPL queues are small (median 100 shares per level) and turn over quickly, so the "fully
     persistent" deficit is absorbed by historical cancellations and executions at the same
     prices.
   - The ρ = 1 median is about 0 by 5–10 s for Q ≤ 132 and by 10–30 s for Q ≥ 330.
4. **Price.**
   - Only **ρ = 1** moves the simulated best bid, because for ρ < 1 every historical level keeps
     (1−ρ)H > 0.
   - The immediate median best-bid move is 0, −2, −7 and −13 ticks for the four Q values. For
     ρ = 1 it reverts within about 1–2 s (Q ≤ 330) or 2–5 s (Q = 660).
   - The mean simulated-mid move at ρ = 1 for Q = 660 goes −6.8 → −3.2 (0.5–1 s) → −0.9 (2–5 s)
     → −0.09 ticks (10–30 s). The ask side is unchanged, by construction.
5. **Execution cost of a later sell** (`execution_costs.csv.gz`, `figures/6_execution_cost_curves.png`).
   Median cost vs the historical mid at that time, at Q = 330:

   | Probe size | Pre-shock historical | Immediately after the shock (all ρ) | 1–2 s later, ρ = 1 vs ρ = 0 | 10–30 s later, all ρ |
   |---|---|---|---|---|
   | 66 shares | 1.29 bps | 2.57 bps | 1.74 vs 1.29 bps | 1.29 bps |
   | 660 shares | 2.44 bps | 3.45 bps | 3.08 vs 2.51 bps | 2.51–2.59 bps |

   So by 10–30 s the cost is within about 0.05 bps of the historical book at every ρ.

## Part 6 — The 10-level observable range

Window churn is heavy. In a 60 s window about 117 prices enter the observed range and about 119
leave it, and about 105 of the entries are prices reappearing after being unobserved. They are
re-initialized as unaffected, as specified.

**Where the initial deficit has gone after 60 s** (`observability_censoring.csv`):

| Q | Absorbed by historical queue depletion | Censored (left the range carrying a deficit) | Still visible | Starts where ≥ 1 impacted price was censored |
|---|---|---|---|---|
| 66 | 88.1% | 9.0% | 2.9% | 12% |
| 132 | 87.2% | 10.3% | 2.5% | 19% |
| 330 | 83.1% | 14.5% | 2.4% | 34% |
| 660 | 74.6% | 22.3% | 3.2% | 54% |

- **Censored deficits** occur when a price rally pushes the impacted prices below the 10th visible
  level. Their fate is unknown, so they are neither counted as zero nor carried as known liquidity.
  This share is a measure of the uncertainty the 10-level limit introduces, and it grows with Q.
- **Reappearing prices start unaffected.** A price that reappears after being unobserved begins
  with no deficit, so persistence is understated wherever the true deficit survived out of view.
- **The ask side is never shocked.** The simulated mid uses the historical ask.
- **No unobserved depth is assumed.** No 11th level is assumed, and depth beyond the visible
  levels is never extrapolated. A sell larger than visible depth is reported unfilled.

## Further limitations

- **Snapshot differences, not event replay.** Net changes per price can't distinguish whether
  historical executions or cancellations at that price would have hit our shadow deficit or the
  remaining queue. The min rule implicitly assumes the historical depletion falls on the deficit
  first.
- **A single day.** Only one AAPL day (2012-06-21) is used.
- **Sampled starts.** Starts are 10:00–15:30, once per minute (331 starts).
- **Executed-volume proxy.** The captured execution figures (visible and hidden) may not equal
  consolidated market volume.

## Files (`outputs/lobster_impact/`)

| File | Contents |
|---|---|
| `historical_liquidity_summary.csv` | Full-day percentile table |
| `historical_snapshot_depth.csv.gz` | Per-snapshot depth from the 1 s clock sample |
| `impact_recovery_summary.csv` | Percentiles across starts, per Q × ρ × bin |
| `impact_recovery_per_start.csv.gz` | All per-start metrics |
| `simulated_book_levels.csv.gz` | Detailed per-level simulated book: absolute prices, simulated and historical quantity at each price |
| `execution_costs.csv.gz`, `execution_cost_summary.csv` | Execution costs |
| `initial_shocks.csv` | Initial fills and unfilled quantities |
| `observability_censoring.csv` | Censoring counts and quantities |
| `study_config.json` | Settings, Q, executed-volume proxy, censoring totals |
| `figures/` | Plots 1–6 (3b = simulated vs historical total depth, 5a/5b = best bid and mid) |
