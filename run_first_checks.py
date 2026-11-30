import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lobster_replay.data import load_lobster
from lobster_replay.book import PRICE_SCALE, book_from_row
from lobster_replay.execution import sweep_sell
from lobster_replay.impact import bid_side
from lobster_replay.simulation import latest_snapshot_index
from lobster_replay.twap_sweep import RhoChildBook


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--message", required=True)
    parser.add_argument("--orderbook", required=True)

    parser.add_argument("--parent-quantity", type=int, default=None)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--rho", type=float, default=0.0,
                        help="Model B mixing weight: 0 = full replenishment, 1 = full persistence")

    args = parser.parse_args()

    output_dir = Path("outputs/lobster_first_pass")
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_lobster(
        args.message,
        args.orderbook,
        n_levels=10,
    )

    # Inspect the first snapshot
    first_book = book_from_row(
        data.orderbook.iloc[0].to_numpy(),
        data.n_levels,
    )

    print("\nFIRST SNAPSHOT")
    print("----------------------")
    print("Timestamp:", data.times[0])
    print("Best bid:", first_book.best_bid)
    print("Best ask:", first_book.best_ask)
    print("Mid-price:", first_book.mid_price)

    print("\nBID BOOK")
    print("----------------------")

    for price, size in zip(
        first_book.bid_prices,
        first_book.bid_sizes,
    ):
        print(f"Price: {price:.4f}, Quantity: {size}")

    # Sweep curve
    quantities = [100, 250, 500, 1000, 2000, 5000]

    sweep_records = []

    print("\nSWEEP EXPERIMENT")
    print("----------------------")

    for quantity in quantities:

        result = sweep_sell(first_book, quantity)

        sweep_records.append({
            "quantity": quantity,
            "filled": result.filled_quantity,
            "unfilled": result.unfilled_quantity,
            "average_price": result.average_price,
            "levels_touched": result.levels_touched,
            "shares_beyond_best_bid": (
                result.shares_beyond_best_bid
            ),
        })

        print(
            f"Q={quantity:5d} | "
            f"Filled={result.filled_quantity:5d} | "
            f"Unfilled={result.unfilled_quantity:5d} | "
            f"Average price={result.average_price:.4f}"
        )

    sweep_df = pd.DataFrame(sweep_records)

    sweep_df.to_csv(
        output_dir / "first_snapshot_sweep.csv",
        index=False,
    )

    # Optional TWAP smoke test
    if args.parent_quantity is not None:

        print("\nTWAP SIMULATION")
        print("----------------------")

        trades, summary = twap_smoke_test(
            data,
            parent_quantity=args.parent_quantity,
            start_time=float(data.times[0]),
            duration_seconds=args.duration,
            interval_seconds=args.interval,
            rho=args.rho,
        )

        for key, value in summary.items():
            print(f"{key}: {value}")

        trades.to_csv(
            output_dir / "twap_trades.csv",
            index=False,
        )


def twap_smoke_test(data, parent_quantity, start_time, duration_seconds, interval_seconds, rho):
    """Equal-slice TWAP through Model B (RhoChildBook); unfilled shares carry forward."""
    n_slices = round(duration_seconds / interval_seconds)
    if n_slices <= 0 or not np.isclose(n_slices * interval_seconds, duration_seconds):
        raise ValueError("Duration must be divisible by interval")
    slice_sizes = np.full(n_slices, parent_quantity // n_slices, dtype=int)
    slice_sizes[: parent_quantity % n_slices] += 1

    ob, times = data.orderbook.to_numpy(np.int64), data.times
    j = latest_snapshot_index(times, start_time)
    arrival_mid = book_from_row(ob[j], data.n_levels).mid_price
    book = RhoChildBook(*bid_side(ob[j]), rho)

    records, filled_total, scheduled = [], 0.0, 0
    for k in range(n_slices):
        decision_time = start_time + k * interval_seconds
        jt = latest_snapshot_index(times, decision_time)
        while j < jt:                                   # apply all snapshots <= decision time
            j += 1
            book.step(*bid_side(ob[j]))
        scheduled += int(slice_sizes[k])
        child = scheduled - filled_total                # carry unfilled shares forward
        fills, unfilled, _ = book.trade(child)
        filled = child - unfilled
        proceeds = sum(p * f for p, f in fills) / PRICE_SCALE
        filled_total += filled
        records.append({
            "decision_time": decision_time, "snapshot_time": float(times[j]), "snapshot_index": j,
            "scheduled_quantity": int(slice_sizes[k]), "child_quantity": child,
            "filled_quantity": filled, "unfilled_quantity": unfilled,
            "average_price": proceeds / filled if filled else np.nan, "proceeds": proceeds,
            "levels_touched": len(fills), "shares_beyond_best_bid": sum(f for _, f in fills[1:]),
            "mid_price": book_from_row(ob[j], data.n_levels).mid_price,
        })

    trades = pd.DataFrame(records)
    filled_q = trades.filled_quantity.sum()
    avg = trades.proceeds.sum() / filled_q if filled_q else np.nan
    beyond = trades.shares_beyond_best_bid.sum()
    summary = {
        "rho": rho,
        "parent_quantity": parent_quantity,
        "filled_quantity": filled_q,
        "unfilled_quantity": parent_quantity - filled_q,
        "completion_rate": filled_q / parent_quantity,
        "arrival_mid": arrival_mid,
        "average_execution_price": avg,
        "implementation_shortfall_bps": (arrival_mid - avg) / arrival_mid * 10_000,
        "total_proceeds": trades.proceeds.sum(),
        "shares_beyond_best_bid": beyond,
        "fraction_beyond_best_bid": beyond / filled_q if filled_q else np.nan,
    }
    return trades, summary


if __name__ == "__main__":
    main()
