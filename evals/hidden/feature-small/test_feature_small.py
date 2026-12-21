"""Hidden tests for feature-small: Cart.remove.

They only add each product once, so that the bug in Cart.add, which the task
does not ask to fix, does not matter.
"""

import pytest

from shopcart.cart import Cart
from shopcart.catalog import Product

MUG = Product("MUG", "Mug", 850)
PEN = Product("PEN", "Pen", 125)


def cart_with(*lines):
    cart = Cart()
    for product, quantity in lines:
        cart.add(product, quantity)
    return cart


def test_remove_without_quantity_removes_the_product():
    cart = cart_with((MUG, 3), (PEN, 1))
    assert cart.remove("MUG") is None
    assert cart.quantities() == {"PEN": 1}
    assert cart.subtotal() == 125


def test_remove_some_of_a_product():
    cart = cart_with((MUG, 3), (PEN, 1))
    assert cart.remove("MUG", 2) is None
    assert cart.quantities() == {"MUG": 1, "PEN": 1}
    assert cart.subtotal() == 975


def test_removing_all_of_a_product_removes_it():
    cart = cart_with((MUG, 2), (PEN, 1))
    cart.remove("MUG", 2)
    assert cart.quantities() == {"PEN": 1}


def test_unknown_sku_raises_key_error_and_changes_nothing():
    cart = cart_with((PEN, 1))
    with pytest.raises(KeyError):
        cart.remove("MUG")
    with pytest.raises(KeyError):
        cart.remove("MUG", 1)
    assert cart.quantities() == {"PEN": 1}


@pytest.mark.parametrize("quantity", [0, -1, 4])
def test_invalid_quantity_raises_value_error_and_changes_nothing(quantity):
    cart = cart_with((MUG, 3))
    with pytest.raises(ValueError):
        cart.remove("MUG", quantity)
    assert cart.quantities() == {"MUG": 3}


def test_a_removed_product_can_be_added_again():
    cart = cart_with((MUG, 1))
    cart.remove("MUG")
    cart.add(MUG, 2)
    assert cart.quantities() == {"MUG": 2}
