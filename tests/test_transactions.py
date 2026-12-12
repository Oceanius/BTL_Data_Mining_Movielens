"""Test cho transactions.py (pytest). Người phụ trách: C."""
from __future__ import annotations

import pandas as pd

from src.transactions import (
    build_user_transactions,
    limit_to_top_items,
    to_onehot,
)


def _sample_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3],
            "movie_id": [10, 20, 30, 10, 40, 20, 50],
            "rating": [4.5, 3.0, 4.0, 2.5, 3.5, 5.0, 4.0],
            "timestamp": [100, 200, 300, 400, 500, 600, 700],
        }
    )


def test_user_transactions_only_liked():
    """Giao dịch chỉ chứa phim có rating >= threshold."""
    df = _sample_ratings()
    tx = build_user_transactions(df, threshold=4.0)
    assert len(tx) == 2
    assert set(tx[0]) == {10, 30}
    assert set(tx[1]) == {20, 50}


def test_no_empty_transactions():
    """Không có giao dịch rỗng."""
    df = _sample_ratings()
    tx = build_user_transactions(df, threshold=4.5)
    assert all(len(t) > 0 for t in tx)
    assert len(tx) == 2  # user 1 (10) và user 3 (20), user 2 bị loại


def test_onehot_shape():
    """Số hàng = số giao dịch, số cột = số item khác nhau."""
    tx = [[10, 20], [20, 30, 40], [10, 40]]
    onehot = to_onehot(tx)
    assert onehot.shape == (3, 4)
    assert onehot.dtypes.eq(bool).all()


def test_limit_to_top_items():
    """Chỉ còn tối đa top_n item."""
    tx = [[1, 2, 3], [1, 2, 4], [1, 5], [6]]
    limited = limit_to_top_items(tx, top_n=2)
    remaining_items = {item for t in limited for item in t}
    assert len(remaining_items) <= 2
    assert remaining_items == {1, 2}
    assert all(len(t) > 0 for t in limited)
