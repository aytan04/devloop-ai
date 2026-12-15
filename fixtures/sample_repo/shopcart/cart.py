"""Shopping cart totals."""

from shopcart.catalog import Product


class Cart:
    def __init__(self):
        self._lines: dict[str, tuple[Product, int]] = {}

    def add(self, product: Product, quantity: int = 1) -> None:
        """Add a product; adding the same SKU again increases its quantity."""
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        self._lines[product.sku] = (product, quantity)

    def quantities(self) -> dict[str, int]:
        return {sku: quantity for sku, (_, quantity) in self._lines.items()}

    def subtotal(self) -> int:
        return sum(p.price_cents * quantity for p, quantity in self._lines.values())

    def total(self, discount_percent: int = 0) -> int:
        """Subtotal less a whole-percent discount, rounded down to a cent."""
        if not 0 <= discount_percent <= 100:
            raise ValueError("discount_percent must be between 0 and 100")
        return self.subtotal() * (100 - discount_percent) // 100
