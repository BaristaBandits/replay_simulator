import pandas as pd

from lobster_replay.data import load_lobster


def test_load_lobster(tmp_path):

    messages = pd.DataFrame([
        [34200.0, 1, 100, 100, 1000000, -1],
        [34200.1, 4, 101, 50, 1000000, 1],
    ])

    orderbook_row = []

    for i in range(10):

        orderbook_row.extend([
            1000100 + i * 100,
            100,
            1000000 - i * 100,
            100,
        ])

    orderbook = pd.DataFrame([
        orderbook_row,
        orderbook_row,
    ])

    message_path = tmp_path / "message.csv"
    orderbook_path = tmp_path / "orderbook.csv"

    messages.to_csv(message_path, header=False, index=False)
    orderbook.to_csv(orderbook_path, header=False, index=False)

    data = load_lobster(
        message_path,
        orderbook_path,
        n_levels=10,
    )

    assert len(data.messages) == 2
    assert len(data.orderbook) == 2
    assert data.n_levels == 10
    assert data.times[0] == 34200.0
