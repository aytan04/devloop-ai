"""Pagination for product listings. Pages are numbered from 1."""


def page_count(total_items: int, per_page: int) -> int:
    """Number of pages needed to show every item."""
    if per_page < 1:
        raise ValueError("per_page must be at least 1")
    return total_items // per_page


def paginate(items: list, page: int, per_page: int) -> list:
    """Return the items on the given page."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be at least 1")
    start = (page - 1) * per_page
    return items[start : start + per_page]
