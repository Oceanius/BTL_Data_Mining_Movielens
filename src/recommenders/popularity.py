"""Baseline: gợi ý theo độ phổ biến. Người phụ trách: E."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Gợi ý top phim phổ biến cho mọi user; cũng là fallback cho model khác."""

    def __init__(self, strategy: str = "bayesian", min_votes: int = 20):
        """strategy: "count" (số lượt), "mean" (rating TB) hoặc "bayesian" (trung bình có damping)."""
        raise NotImplementedError

    def fit(self, train_df):
        """Tính điểm phổ biến của từng phim và sắp xếp sẵn."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Lấy top phim chưa xem theo bảng xếp hạng."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Trả về điểm phổ biến của mọi phim."""
        raise NotImplementedError

    def top_movies(self, n: int = 10) -> list:
        """Top n phim toàn cục (dùng cho cold-start user mới)."""
        raise NotImplementedError
