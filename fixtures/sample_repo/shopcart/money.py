"""Money helpers. Amounts are integer cents throughout the library."""


def parse_price(text: str) -> int:
    """Parse a price such as "$19.99" or "1,250" into cents."""
    cleaned = text.strip().lstrip("$").replace(",", ".")
    parts = cleaned.split(".")
    dollars = int(parts[0])
    cents = int(parts[1].ljust(2, "0")[:2]) if len(parts) > 1 else 0
    return dollars * 100 + cents


def format_price(cents: int) -> str:
    """Format cents for display, e.g. 125000 -> "$1,250.00"."""
    return f"${cents // 100:,}.{cents % 100:02d}"
