import pytest

from shopcart.pagination import page_count, paginate


def test_page_count_exact_fit():
    assert page_count(20, 10) == 2


def test_page_count_includes_partial_last_page():
    assert page_count(21, 10) == 3


def test_paginate_last_page():
    assert paginate([1, 2, 3, 4, 5], page=3, per_page=2) == [5]


def test_page_count_rejects_invalid_page_size():
    with pytest.raises(ValueError):
        page_count(10, 0)
