import pytest

from shopcart.cart import Cart
from shopcart.catalog import Product

MUG = Product("MUG", "Mug", 850)
PEN = Product("PEN", "Pen", 125)


def test_subtotal():
    cart = Cart()
    cart.add(MUG, 2)
    cart.add(PEN)
    assert cart.subtotal() == 1825


def test_adding_same_product_accumulates_quantity():
    cart = Cart()
    cart.add(MUG, 2)
    cart.add(MUG)
    assert cart.quantities() == {"MUG": 3}


def test_total_with_discount():
    cart = Cart()
    cart.add(PEN)
    assert cart.total(discount_percent=10) == 112


@pytest.mark.parametrize("quantity", [0, -1])
def test_add_rejects_invalid_quantity(quantity):
    with pytest.raises(ValueError):
        Cart().add(MUG, quantity)
