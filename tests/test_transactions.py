"""Test cho transactions.py (pytest). Người phụ trách: C."""
from __future__ import annotations



def test_user_transactions_only_liked():
    """Giao dịch chỉ chứa phim có rating >= threshold."""
    raise NotImplementedError


def test_no_empty_transactions():
    """Không có giao dịch rỗng."""
    raise NotImplementedError


def test_onehot_shape():
    """Số hàng = số giao dịch, số cột = số item khác nhau."""
    raise NotImplementedError


def test_limit_to_top_items():
    """Chỉ còn tối đa top_n item."""
    raise NotImplementedError
