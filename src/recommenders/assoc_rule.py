"""Hệ khuyến nghị dựa trên luật kết hợp. Người phụ trách: D."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class AssocRuleRecommender(BaseRecommender):
    """Gợi ý bằng luật {phim đã thích} -> {phim mới}; fallback sang Popularity khi không luật nào khớp."""

    def __init__(self, min_support: float, min_conf: float, min_lift: float, algo: str = "fpgrowth", agg: str = "max", threshold: float = 4.0, fallback=None):
        """agg: cách gộp điểm luật ("max", "sum", "mean"); fallback là một BaseRecommender."""
        raise NotImplementedError

    def fit(self, train_df):
        """Dựng transactions từ train, khai phá itemsets, sinh luật, lọc; đồng thời fit fallback."""
        raise NotImplementedError

    def get_liked_items(self, user_id: int) -> set:
        """Tập phim user thích trong train (rating >= threshold)."""
        raise NotImplementedError

    def match_rules(self, liked_items: set):
        """Tìm luật có antecedent là tập con của liked_items."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Với mỗi luật khớp, cộng/lấy max điểm (confidence hoặc lift) cho consequent."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Xếp hạng theo điểm, loại phim đã xem; thiếu thì bổ sung từ fallback và ghi nhận."""
        raise NotImplementedError

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """Gợi ý cho user mới từ danh sách phim họ chọn (demo)."""
        raise NotImplementedError

    def explain(self, user_id: int, movie_id: int) -> list:
        """Trả về các luật dẫn đến gợi ý (giải thích "vì bạn đã thích ...")."""
        raise NotImplementedError

    def fallback_rate(self) -> float:
        """Tỉ lệ lần gọi recommend phải dùng fallback."""
        raise NotImplementedError
