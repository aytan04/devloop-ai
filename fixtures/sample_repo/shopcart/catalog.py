"""Product catalog loaded from CSV."""

import csv
import io
from dataclasses import dataclass

from shopcart.money import parse_price


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    price_cents: int


def load_catalog(csv_text: str) -> dict[str, Product]:
    """Build a SKU -> Product mapping from CSV with sku,name,price columns."""
    rows = csv.DictReader(io.StringIO(csv_text))
    return {
        row["sku"]: Product(row["sku"], row["name"], parse_price(row["price"]))
        for row in rows
    }
