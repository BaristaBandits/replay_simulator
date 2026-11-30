from dataclasses import dataclass

import numpy as np


PRICE_SCALE = 10_000


@dataclass
class OrderBook:

    bid_prices: np.ndarray
    bid_sizes: np.ndarray

    ask_prices: np.ndarray
    ask_sizes: np.ndarray

    @property
    def best_bid(self):
        if len(self.bid_prices) == 0:
            return np.nan

        return float(self.bid_prices[0])

    @property
    def best_ask(self):
        if len(self.ask_prices) == 0:
            return np.nan

        return float(self.ask_prices[0])

    @property
    def mid_price(self):

        if len(self.bid_prices) == 0 or len(self.ask_prices) == 0:
            raise ValueError("Cannot calculate mid-price: empty book side")

        return (self.best_bid + self.best_ask) / 2


def book_from_row(row, n_levels=10, validate_spread=True):

    row = np.asarray(row, dtype=float)

    if len(row) != 4 * n_levels:
        raise ValueError(
            f"Expected {4 * n_levels} values, got {len(row)}"
        )

    if not np.isfinite(row).all():
        raise ValueError("Non-finite values in orderbook row")

    levels = row.reshape(n_levels, 4)

    ask_prices_raw = levels[:, 0]
    ask_sizes_raw = levels[:, 1]

    bid_prices_raw = levels[:, 2]
    bid_sizes_raw = levels[:, 3]

    # Validate quantities are integer-valued
    for sizes in (ask_sizes_raw, bid_sizes_raw):
        if np.any(sizes < 0) or not np.allclose(sizes, np.round(sizes)):
            raise ValueError("Invalid orderbook quantities")

    ask_sizes_raw = ask_sizes_raw.astype(np.int64)
    bid_sizes_raw = bid_sizes_raw.astype(np.int64)

    # Ignore dummy/empty levels
    ask_mask = (ask_sizes_raw > 0) & (ask_prices_raw > 0)
    bid_mask = (bid_sizes_raw > 0) & (bid_prices_raw > 0)

    ask_prices = ask_prices_raw[ask_mask] / PRICE_SCALE
    ask_sizes = ask_sizes_raw[ask_mask]

    bid_prices = bid_prices_raw[bid_mask] / PRICE_SCALE
    bid_sizes = bid_sizes_raw[bid_mask]

    # Verify price priority
    if np.any(np.diff(ask_prices) < 0):
        raise ValueError("Ask prices are not sorted ascending")

    if np.any(np.diff(bid_prices) > 0):
        raise ValueError("Bid prices are not sorted descending")

    if validate_spread:
        if len(bid_prices) and len(ask_prices):
            if bid_prices[0] >= ask_prices[0]:
                raise ValueError("Locked or crossed order book")

    return OrderBook(
        bid_prices=bid_prices,
        bid_sizes=bid_sizes,
        ask_prices=ask_prices,
        ask_sizes=ask_sizes,
    )
