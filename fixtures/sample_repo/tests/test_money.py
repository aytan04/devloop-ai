import pytest

from shopcart.money import format_price, parse_price


@pytest.mark.parametrize(
    "text, cents",
    [("$19.99", 1999), ("5", 500), ("0.5", 50), (" $3.00 ", 300)],
)
def test_parse_price(text, cents):
    assert parse_price(text) == cents


def test_format_price():
    assert format_price(125000) == "$1,250.00"
    assert format_price(5) == "$0.05"
