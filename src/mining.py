"""Bước 5: Khai phá tập phổ biến (Apriori, FP-Growth, Eclat) và benchmark. Người phụ trách: C."""
from __future__ import annotations

import pandas as pd


def run_apriori(onehot: pd.DataFrame, min_support: float, max_len: int | None = None) -> pd.DataFrame:
    """Bọc mlxtend apriori; trả về DataFrame (support, itemsets)."""
    raise NotImplementedError


def run_fpgrowth(onehot: pd.DataFrame, min_support: float, max_len: int | None = None) -> pd.DataFrame:
    """Bọc mlxtend fpgrowth; trả về DataFrame (support, itemsets)."""
    raise NotImplementedError


def run_eclat(transactions: list, min_support: float, max_len: int | None = None) -> pd.DataFrame:
    """Tự cài Eclat (định dạng dọc, giao tập TID); cùng định dạng đầu ra với hai hàm trên."""
    raise NotImplementedError


def benchmark(transactions: list, algos: list, supports: list, max_len: int | None = None) -> pd.DataFrame:
    """Với mỗi (thuật toán, min_support) đo thời gian, RAM đỉnh, số itemset. Lưu bằng save_result."""
    raise NotImplementedError


def compare_rating_thresholds(df: pd.DataFrame, thresholds: list, min_support: float) -> pd.DataFrame:
    """So sánh số giao dịch/itemset khi đổi ngưỡng rating (3.5, 4.0, 4.5)."""
    raise NotImplementedError


def check_same_result(res_a: pd.DataFrame, res_b: pd.DataFrame) -> bool:
    """Kiểm tra hai thuật toán cho cùng tập itemset và support (xác nhận cài đặt đúng)."""
    raise NotImplementedError


def maximal_itemsets(freq: pd.DataFrame) -> pd.DataFrame:
    """Lọc tập phổ biến tối đại (không có tập cha phổ biến)."""
    raise NotImplementedError


def closed_itemsets(freq: pd.DataFrame) -> pd.DataFrame:
    """Lọc tập phổ biến đóng (không có tập cha cùng support)."""
    raise NotImplementedError


def itemsets_by_length(freq: pd.DataFrame) -> pd.DataFrame:
    """Thống kê số itemset theo độ dài."""
    raise NotImplementedError


def itemsets_to_readable(freq: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Đổi movie_id trong itemsets thành tên phim để đọc."""
    raise NotImplementedError
