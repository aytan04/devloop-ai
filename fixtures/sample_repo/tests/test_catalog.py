from shopcart.catalog import Product, load_catalog


def test_load_catalog():
    catalog = load_catalog("sku,name,price\nMUG,Mug,$8.50\nPEN,Pen,$1.25\n")
    assert catalog == {
        "MUG": Product("MUG", "Mug", 850),
        "PEN": Product("PEN", "Pen", 125),
    }


def test_load_catalog_with_thousands_separator():
    catalog = load_catalog('sku,name,price\nDESK,Standing desk,"$1,250.00"\n')
    assert catalog["DESK"].price_cents == 125000
