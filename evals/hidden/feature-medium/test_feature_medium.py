"""Hidden tests for feature-medium: load_catalog raises CatalogError.

No price has a thousands separator, so that the bug in parse_price, which the
task does not ask to fix, does not matter.
"""

import pytest

from shopcart.catalog import CatalogError, load_catalog


def test_catalog_error_is_a_value_error():
    assert issubclass(CatalogError, ValueError)


def test_a_valid_catalog_loads_as_before():
    catalog = load_catalog("sku,name,price\nMUG,Mug,$8.50\nPEN,Pen,$1.25\n")
    assert sorted(catalog) == ["MUG", "PEN"]
    assert (catalog["MUG"].name, catalog["MUG"].price_cents) == ("Mug", 850)
    assert (catalog["PEN"].name, catalog["PEN"].price_cents) == ("Pen", 125)


def test_columns_may_come_in_any_order():
    catalog = load_catalog("price,sku,name\n$8.50,MUG,Mug\n")
    assert catalog["MUG"].price_cents == 850


@pytest.mark.parametrize(
    "csv_text, missing",
    [
        ("sku,name\nMUG,Mug\n", ["price"]),
        ("name,price\nMug,$8.50\n", ["sku"]),
        ("sku,price\nMUG,$8.50\n", ["name"]),
        ("sku\nMUG\n", ["name", "price"]),
    ],
)
def test_a_missing_column_is_named(csv_text, missing):
    with pytest.raises(CatalogError) as raised:
        load_catalog(csv_text)
    for column in missing:
        assert column in str(raised.value)


@pytest.mark.parametrize(
    "csv_text",
    [
        "sku,name,price\nMUG,Mug,$8.50\n,Pen,$1.25\n",
        # The short row has no value for the last column, sku.
        "name,price,sku\nMug,$8.50,MUG\nPen,$1.25\n",
    ],
    ids=["empty", "missing"],
)
def test_an_empty_or_missing_sku_names_the_line(csv_text):
    with pytest.raises(CatalogError, match=r"\bline 3\b"):
        load_catalog(csv_text)


def test_a_repeated_sku_names_the_sku_and_the_line():
    text = "sku,name,price\nMUG,Mug,$8.50\nPEN,Pen,$1.25\nMUG,Big mug,$9.00\n"
    with pytest.raises(CatalogError, match=r"\bline 4\b") as raised:
        load_catalog(text)
    assert "MUG" in str(raised.value)


@pytest.mark.parametrize("price", ["", "abc", "$"])
def test_an_invalid_price_names_the_line(price):
    with pytest.raises(CatalogError, match=r"\bline 2\b"):
        load_catalog(f"sku,name,price\nMUG,Mug,{price}\n")


def test_a_missing_price_names_the_line():
    with pytest.raises(CatalogError, match=r"\bline 3\b"):
        load_catalog("sku,name,price\nMUG,Mug,$8.50\nPEN,Pen\n")
