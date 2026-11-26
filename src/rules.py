"""Bước 6: Sinh và phân tích luật kết hợp. Người phụ trách: D."""
from __future__ import annotations

import pandas as pd


def generate_rules(freq: pd.DataFrame, metric: str = "confidence", min_threshold: float = 0.6) -> pd.DataFrame:
    """Bọc mlxtend association_rules để sinh luật từ tập phổ biến."""
    raise NotImplementedError


def add_metrics(rules: pd.DataFrame) -> pd.DataFrame:
    """Thêm lift, leverage, conviction, zhangs_metric, độ dài antecedent/consequent (nếu chưa có)."""
    raise NotImplementedError


def filter_rules(rules: pd.DataFrame, min_conf: float, min_lift: float, max_antecedent_len: int | None = None, single_consequent: bool = True) -> pd.DataFrame:
    """Lọc luật theo ngưỡng; tùy chọn chỉ giữ luật có 1 phim ở vế phải."""
    raise NotImplementedError


def remove_redundant_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Bỏ luật dư thừa: cùng consequent, antecedent dài hơn nhưng confidence không tăng."""
    raise NotImplementedError


def top_rules(rules: pd.DataFrame, by: str = "lift", n: int = 20) -> pd.DataFrame:
    """Lấy n luật đứng đầu theo tiêu chí (lift, confidence, leverage...)."""
    raise NotImplementedError


def rules_to_readable(rules: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Hiển thị luật dạng "{Toy Story, Aladdin} -> {Lion King}" thay vì ID."""
    raise NotImplementedError


def group_rules_by_franchise(rules: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhãn luật "cùng franchise" (Star Wars, LOTR...) bằng cách so khớp tên phim, để tách luật hiển nhiên khỏi luật bất ngờ."""
    raise NotImplementedError


def find_surprising_rules(rules: pd.DataFrame, movies: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Lọc luật lift cao, support đủ lớn và không cùng franchise/thể loại."""
    raise NotImplementedError


def rule_summary_stats(rules: pd.DataFrame) -> pd.DataFrame:
    """Thống kê phân bố support, confidence, lift của tập luật."""
    raise NotImplementedError


def sensitivity_analysis(freq: pd.DataFrame, confs: list, lifts: list) -> pd.DataFrame:
    """Số luật thu được khi thay đổi min_conf và min_lift (bảng cho báo cáo)."""
    raise NotImplementedError


def rules_for_items(rules: pd.DataFrame, items: set) -> pd.DataFrame:
    """Trả về các luật có antecedent là tập con của items (dùng cho recommender và demo)."""
    raise NotImplementedError
