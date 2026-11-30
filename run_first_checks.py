import argparse
from pathlib import Path

import pandas as pd

from lobster_replay.data import load_lobster
from lobster_replay.book import book_from_row
from lobster_replay.execution import sweep_sell
from lobster_replay.simulation import simulate_twap


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--message", required=True)
    parser.add_argument("--orderbook", required=True)

    parser.add_argument("--parent-quantity", type=int, default=None)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--interval", type=float, default=5)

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

        result = simulate_twap(
            data=data,
            parent_quantity=args.parent_quantity,
            start_time=float(data.times[0]),
            duration_seconds=args.duration,
            interval_seconds=args.interval,
        )

        for key, value in result.summary().items():
            print(f"{key}: {value}")

        result.trades.to_csv(
            output_dir / "twap_trades.csv",
            index=False,
        )


if __name__ == "__main__":
    main()
