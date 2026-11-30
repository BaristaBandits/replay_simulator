from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


MESSAGE_COLUMNS = [
    "time",
    "event_type",
    "order_id",
    "size",
    "price",
    "direction",
]


@dataclass
class LOBSTERData:
    messages: pd.DataFrame
    orderbook: pd.DataFrame

    @property
    def times(self):
        return self.messages["time"].to_numpy(dtype=float)

    @property
    def n_levels(self):
        return self.orderbook.shape[1] // 4


def load_lobster(message_path, orderbook_path, n_levels=10):

    message_path = Path(message_path)
    orderbook_path = Path(orderbook_path)

    if not message_path.exists():
        raise FileNotFoundError(message_path)

    if not orderbook_path.exists():
        raise FileNotFoundError(orderbook_path)

    messages = pd.read_csv(message_path, header=None)
    orderbook = pd.read_csv(orderbook_path, header=None)

    # Validate message file
    if messages.shape[1] != 6:
        raise ValueError(
            f"Expected 6 message columns, got {messages.shape[1]}"
        )

    messages.columns = MESSAGE_COLUMNS

    # Validate order book file
    expected_columns = 4 * n_levels

    if orderbook.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} orderbook columns, "
            f"got {orderbook.shape[1]}"
        )

    # Both files must have the same number of rows
    if len(messages) != len(orderbook):
        raise ValueError(
            f"Row mismatch: {len(messages)} messages, "
            f"{len(orderbook)} orderbook rows"
        )

    # Validate timestamps
    messages["time"] = pd.to_numeric(
        messages["time"], errors="raise"
    )

    times = messages["time"].to_numpy(dtype=float)

    if not np.isfinite(times).all():
        raise ValueError("Non-finite timestamps found")

    if np.any(np.diff(times) < 0):
        raise ValueError("Timestamps are not sorted")

    # Validate orderbook values
    orderbook = orderbook.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(orderbook.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite orderbook values found")

    print("LOBSTER data loaded successfully")
    print(f"Message rows: {len(messages):,}")
    print(f"Orderbook rows: {len(orderbook):,}")
    print(f"Orderbook levels: {n_levels}")
    print(f"Time range: {times[0]:.6f} to {times[-1]:.6f}")

    return LOBSTERData(
        messages=messages,
        orderbook=orderbook,
    )
