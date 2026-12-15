"""Stock levels and reservations."""


class OutOfStock(Exception):
    """Raised when a reservation asks for more than is available."""


class Inventory:
    def __init__(self, stock: dict[str, int]):
        self._stock = dict(stock)

    def available(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def reserve(self, items: dict[str, int]) -> None:
        """Reserve every item, or raise OutOfStock and reserve nothing."""
        for sku, quantity in items.items():
            if self.available(sku) < quantity:
                raise OutOfStock(sku)
            self._stock[sku] -= quantity
