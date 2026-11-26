"""Bước 4: Chuyển rating thành giao dịch (giỏ hàng). Người phụ trách: C."""
from __future__ import annotations

import pandas as pd


def build_user_transactions(df: pd.DataFrame, threshold: float = 4.0) -> list:
    """Mỗi user là một giao dịch gồm các movie_id có rating >= threshold. Bỏ giao dịch rỗng."""
    raise NotImplementedError


def build_genre_transactions(df: pd.DataFrame, threshold: float = 4.0) -> list:
    """Mỗi user là một giao dịch gồm các thể loại của những phim họ thích."""
    raise NotImplementedError


def build_session_transactions(df: pd.DataFrame, gap_hours: float = 24.0, threshold: float = 4.0) -> list:
    """Cắt lịch sử mỗi user thành các phiên (cách nhau > gap_hours); mỗi phiên là một giao dịch."""
    raise NotImplementedError


def limit_to_top_items(transactions: list, top_n: int) -> list:
    """Chỉ giữ top_n item phổ biến nhất trong mọi giao dịch để one-hot không quá lớn; bỏ giao dịch rỗng sau khi lọc."""
    raise NotImplementedError


def to_onehot(transactions: list) -> pd.DataFrame:
    """Dùng TransactionEncoder (mlxtend) để tạo ma trận bool (hàng = giao dịch, cột = item)."""
    raise NotImplementedError


def transaction_stats(transactions: list) -> dict:
    """Số giao dịch, số item khác nhau, độ dài trung bình/min/max của giao dịch."""
    raise NotImplementedError


def item_frequency(transactions: list) -> pd.Series:
    """Tần suất xuất hiện của từng item (dùng chọn min_support hợp lý)."""
    raise NotImplementedError
