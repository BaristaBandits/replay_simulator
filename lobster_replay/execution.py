from dataclasses import dataclass

import numpy as np

from .book import OrderBook


@dataclass
class SweepResult:

    requested_quantity: int
    filled_quantity: int
    unfilled_quantity: int

    proceeds: float
    levels_touched: int

    shares_beyond_best_bid: int

    @property
    def average_price(self):

        if self.filled_quantity == 0:
            return np.nan

        return self.proceeds / self.filled_quantity


def sweep_sell(book: OrderBook, quantity: int):

    if int(quantity) != quantity or quantity < 0:
        raise ValueError("Quantity must be a non-negative integer")

    quantity = int(quantity)

    remaining = quantity
    proceeds = 0.0

    levels_touched = 0
    shares_beyond_best_bid = 0

    # Sell into bids, starting with the best bid
    for level, (price, available) in enumerate(
        zip(book.bid_prices, book.bid_sizes)
    ):

        if remaining == 0:
            break

        fill = min(remaining, int(available))

        if fill == 0:
            continue

        proceeds += fill * price
        remaining -= fill

        levels_touched += 1

        # All occupied bid levels after the first are beyond best bid
        if level > 0:
            shares_beyond_best_bid += fill

    filled = quantity - remaining

    return SweepResult(
        requested_quantity=quantity,
        filled_quantity=filled,
        unfilled_quantity=remaining,
        proceeds=proceeds,
        levels_touched=levels_touched,
        shares_beyond_best_bid=shares_beyond_best_bid,
    )
