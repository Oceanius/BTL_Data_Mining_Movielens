"""Bước 4: Chuyển rating thành giao dịch (giỏ hàng). Người phụ trách: C."""
from __future__ import annotations

from collections import Counter

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

from .config import (
    COL_GENRES,
    COL_ITEM,
    COL_RATING,
    COL_TS,
    COL_USER,
    RELEVANT_THRESHOLD,
)


def _parse_genre_cell(value: object) -> list[str]:
    if pd.api.types.is_list_like(value):
        return [str(g) for g in value if g and str(g) != "(no genres listed)"]
    if not isinstance(value, str) or not value or value == "(no genres listed)":
        return []
    return [g for g in value.split("|") if g and g != "(no genres listed)"]


def build_user_transactions(
    df: pd.DataFrame, threshold: float = RELEVANT_THRESHOLD
) -> list:
    """Mỗi user là một giao dịch gồm các movie_id có rating >= threshold. Bỏ giao dịch rỗng."""
    liked = df[df[COL_RATING] >= threshold]
    if liked.empty:
        return []
    transactions = []
    for _, group in liked.groupby(COL_USER, sort=False):
        items = list(dict.fromkeys(group[COL_ITEM].tolist()))
        if items:
            transactions.append(items)
    return transactions


def build_genre_transactions(
    df: pd.DataFrame, threshold: float = RELEVANT_THRESHOLD
) -> list:
    """Mỗi user là một giao dịch gồm các thể loại của những phim họ thích."""
    genre_col = "genre_list" if "genre_list" in df.columns else COL_GENRES
    if genre_col not in df.columns:
        raise ValueError(f"DataFrame thiếu cột thể loại ('{COL_GENRES}' hoặc 'genre_list').")

    liked = df[df[COL_RATING] >= threshold]
    if liked.empty:
        return []

    transactions = []
    for _, group in liked.groupby(COL_USER, sort=False):
        genres_seen: dict[str, None] = {}
        for cell in group[genre_col]:
            for g in _parse_genre_cell(cell):
                genres_seen[g] = None
        if genres_seen:
            transactions.append(list(genres_seen.keys()))
    return transactions


def build_session_transactions(
    df: pd.DataFrame,
    gap_hours: float = 24.0,
    threshold: float = RELEVANT_THRESHOLD,
) -> list:
    """Cắt lịch sử mỗi user thành các phiên (cách nhau > gap_hours); mỗi phiên là một giao dịch."""
    liked = df[df[COL_RATING] >= threshold].copy()
    if liked.empty:
        return []

    if pd.api.types.is_numeric_dtype(liked[COL_TS]):
        liked[COL_TS] = pd.to_datetime(liked[COL_TS], unit="s", errors="coerce")
    else:
        liked[COL_TS] = pd.to_datetime(liked[COL_TS], errors="coerce")
    liked = liked.dropna(subset=[COL_TS]).sort_values([COL_USER, COL_TS], kind="stable")

    gap_delta = pd.Timedelta(hours=gap_hours)
    transactions = []
    for _, group in liked.groupby(COL_USER, sort=False):
        time_diffs = group[COL_TS].diff()
        session_ids = (time_diffs > gap_delta).cumsum()
        for _, sess in group.groupby(session_ids, sort=False):
            items = list(dict.fromkeys(sess[COL_ITEM].tolist()))
            if items:
                transactions.append(items)
    return transactions


def limit_to_top_items(transactions: list, top_n: int) -> list:
    """Chỉ giữ top_n item phổ biến nhất trong mọi giao dịch để one-hot không quá lớn; bỏ giao dịch rỗng sau khi lọc."""
    if top_n <= 0 or not transactions:
        return []

    freq = Counter()
    for tx in transactions:
        freq.update(set(tx))

    top_items = {item for item, _ in freq.most_common(top_n)}
    filtered = []
    for tx in transactions:
        kept = [item for item in dict.fromkeys(tx) if item in top_items]
        if kept:
            filtered.append(kept)
    return filtered


def to_onehot(transactions: list) -> pd.DataFrame:
    """Dùng TransactionEncoder (mlxtend) để tạo ma trận bool (hàng = giao dịch, cột = item)."""
    if not transactions:
        return pd.DataFrame()
    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded, columns=te.columns_, dtype=bool)


def transaction_stats(transactions: list) -> dict:
    """Số giao dịch, số item khác nhau, độ dài trung bình/min/max của giao dịch."""
    if not transactions:
        return {
            "num_transactions": 0,
            "num_unique_items": 0,
            "avg_length": 0.0,
            "min_length": 0,
            "max_length": 0,
        }
    unique_items = set()
    lengths = []
    for tx in transactions:
        unique_tx = set(tx)
        unique_items.update(unique_tx)
        lengths.append(len(unique_tx))

    return {
        "num_transactions": len(transactions),
        "num_unique_items": len(unique_items),
        "avg_length": float(sum(lengths) / len(lengths)),
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
    }


def item_frequency(transactions: list) -> pd.Series:
    """Tần suất xuất hiện của từng item (dùng chọn min_support hợp lý)."""
    if not transactions:
        return pd.Series(dtype="float64", name="support")
    counts = Counter()
    for tx in transactions:
        counts.update(set(tx))
    n_tx = len(transactions)
    series = pd.Series(
        {item: count / n_tx for item, count in counts.items()},
        dtype="float64",
        name="support",
    )
    return series.sort_values(ascending=False, kind="stable")
