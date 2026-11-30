import pytest

from lobster_replay.book import book_from_row
from lobster_replay.execution import sweep_sell


def make_book(bid_sizes=None):

    if bid_sizes is None:
        bid_sizes = [100] * 10

    row = []

    for i in range(10):

        ask_price = 1_000_100 + i * 100
        bid_price = 1_000_000 - i * 100

        ask_size = 100
        bid_size = bid_sizes[i]

        row.extend([
            ask_price,
            ask_size,
            bid_price,
            bid_size,
        ])

    return book_from_row(row)


def test_single_level_execution():

    book = make_book()

    result = sweep_sell(book, 50)

    assert result.filled_quantity == 50
    assert result.unfilled_quantity == 0

    assert result.proceeds == pytest.approx(5000)
    assert result.average_price == pytest.approx(100)


def test_multiple_level_execution():

    book = make_book()

    result = sweep_sell(book, 150)

    assert result.filled_quantity == 150
    assert result.unfilled_quantity == 0

    expected_proceeds = 100 * 100 + 50 * 99.99

    assert result.proceeds == pytest.approx(expected_proceeds)

    assert result.levels_touched == 2
    assert result.shares_beyond_best_bid == 50


def test_insufficient_depth():

    book = make_book()

    result = sweep_sell(book, 1500)

    assert result.filled_quantity == 1000
    assert result.unfilled_quantity == 500


def test_empty_level_is_ignored():

    sizes = [100, 0, 100, 100, 100, 100, 100, 100, 100, 100]

    book = make_book(sizes)

    result = sweep_sell(book, 150)

    assert result.filled_quantity == 150
    assert result.unfilled_quantity == 0

    expected_proceeds = 100 * 100 + 50 * 99.98

    assert result.proceeds == pytest.approx(expected_proceeds)

    assert result.shares_beyond_best_bid == 50
