from dataclasses import dataclass

import numpy as np
import pandas as pd

from .book import book_from_row
from .execution import sweep_sell


# Starting window: once per minute 10:00-15:30 (seconds after midnight), excluding the
# first and last 30 minutes of regular trading (09:30-16:00).
START_FIRST, START_LAST, START_EVERY = 36000.0, 55800.0, 60.0


def starting_times(first=START_FIRST, last=START_LAST, every=START_EVERY):
    return np.arange(first, last + 1e-9, every)


def latest_snapshot_index(times, decision_time):

    idx = np.searchsorted(
        times,
        decision_time,
        side="right",
    ) - 1

    if idx < 0:
        raise ValueError(
            f"No historical snapshot available at {decision_time}"
        )

    return int(idx)


@dataclass
class TWAPResult:

    trades: pd.DataFrame
    parent_quantity: int
    arrival_mid: float

    @property
    def filled_quantity(self):
        return int(self.trades["filled_quantity"].sum())

    @property
    def unfilled_quantity(self):
        return self.parent_quantity - self.filled_quantity

    @property
    def total_proceeds(self):
        return float(self.trades["proceeds"].sum())

    @property
    def average_execution_price(self):

        if self.filled_quantity == 0:
            return np.nan

        return self.total_proceeds / self.filled_quantity

    @property
    def completion_rate(self):
        return self.filled_quantity / self.parent_quantity

    @property
    def implementation_shortfall_bps(self):

        avg_price = self.average_execution_price

        if not np.isfinite(avg_price):
            return np.nan

        return (
            (self.arrival_mid - avg_price)
            / self.arrival_mid
            * 10_000
        )

    def summary(self):

        beyond_best = int(
            self.trades["shares_beyond_best_bid"].sum()
        )

        return {
            "parent_quantity": self.parent_quantity,
            "filled_quantity": self.filled_quantity,
            "unfilled_quantity": self.unfilled_quantity,
            "completion_rate": self.completion_rate,
            "arrival_mid": self.arrival_mid,
            "average_execution_price": self.average_execution_price,
            "implementation_shortfall_bps": (
                self.implementation_shortfall_bps
            ),
            "total_proceeds": self.total_proceeds,
            "shares_beyond_best_bid": beyond_best,
            "fraction_beyond_best_bid": (
                beyond_best / self.filled_quantity
                if self.filled_quantity else np.nan
            ),
        }


def simulate_twap(
    data,
    parent_quantity,
    start_time,
    duration_seconds,
    interval_seconds,
):

    if int(parent_quantity) != parent_quantity or parent_quantity <= 0:
        raise ValueError("Parent quantity must be a positive integer")

    parent_quantity = int(parent_quantity)

    if duration_seconds <= 0 or interval_seconds <= 0:
        raise ValueError("Duration and interval must be positive")

    n_slices = round(duration_seconds / interval_seconds)

    if n_slices <= 0 or not np.isclose(
        n_slices * interval_seconds,
        duration_seconds,
    ):
        raise ValueError("Duration must be divisible by interval")

    times = data.times

    # Exact integer allocation of the parent quantity
    slice_sizes = np.full(
        n_slices,
        parent_quantity // n_slices,
        dtype=int,
    )

    remainder = parent_quantity % n_slices
    slice_sizes[:remainder] += 1

    # Arrival mid-price
    arrival_idx = latest_snapshot_index(times, start_time)

    arrival_book = book_from_row(
        data.orderbook.iloc[arrival_idx].to_numpy(),
        data.n_levels,
    )

    arrival_mid = arrival_book.mid_price

    total_filled = 0
    cumulative_scheduled = 0

    trade_records = []

    # Snapshot-reset assumption:
    # Each hypothetical child order is evaluated against the
    # historical book at its decision time, independently of
    # previous hypothetical book depletion.

    for k in range(n_slices):

        decision_time = start_time + k * interval_seconds

        cumulative_scheduled += int(slice_sizes[k])

        # Carry previously unfilled shares forward
        child_quantity = cumulative_scheduled - total_filled

        snapshot_idx = latest_snapshot_index(
            times,
            decision_time,
        )

        snapshot_time = float(times[snapshot_idx])

        book = book_from_row(
            data.orderbook.iloc[snapshot_idx].to_numpy(),
            data.n_levels,
        )

        result = sweep_sell(book, child_quantity)

        total_filled += result.filled_quantity

        trade_records.append({
            "decision_time": decision_time,
            "snapshot_time": snapshot_time,
            "snapshot_index": snapshot_idx,
            "scheduled_quantity": int(slice_sizes[k]),
            "child_quantity": child_quantity,
            "filled_quantity": result.filled_quantity,
            "unfilled_quantity": result.unfilled_quantity,
            "average_price": result.average_price,
            "proceeds": result.proceeds,
            "levels_touched": result.levels_touched,
            "shares_beyond_best_bid": (
                result.shares_beyond_best_bid
            ),
            "mid_price": book.mid_price,
        })

    trades = pd.DataFrame(trade_records)

    return TWAPResult(
        trades=trades,
        parent_quantity=parent_quantity,
        arrival_mid=arrival_mid,
    )
