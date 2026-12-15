import pytest

from shopcart.inventory import Inventory, OutOfStock


def test_reserve_reduces_stock():
    inventory = Inventory({"MUG": 5, "PEN": 10})
    inventory.reserve({"MUG": 2, "PEN": 10})
    assert inventory.available("MUG") == 3
    assert inventory.available("PEN") == 0


def test_reserve_unknown_sku():
    with pytest.raises(OutOfStock):
        Inventory({}).reserve({"MUG": 1})


def test_failed_reservation_leaves_stock_unchanged():
    inventory = Inventory({"MUG": 5, "PEN": 1})
    with pytest.raises(OutOfStock):
        inventory.reserve({"MUG": 2, "PEN": 3})
    assert inventory.available("MUG") == 5
    assert inventory.available("PEN") == 1
