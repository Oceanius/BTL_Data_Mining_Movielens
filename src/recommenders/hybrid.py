"""(Tùy chọn) Mô hình lai. Người phụ trách: D + E."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class HybridRecommender(BaseRecommender):
    """Trộn điểm của nhiều model (vd rule-based + SVD)."""

    def __init__(self, models: list, weights: list):
        """models: danh sách BaseRecommender; weights: trọng số tương ứng."""
        raise NotImplementedError

    def fit(self, train_df):
        """Huấn luyện từng model con."""
        raise NotImplementedError

    def normalize_scores(self, scores: dict) -> dict:
        """Chuẩn hóa điểm về [0,1] (min-max) trước khi trộn."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Tổng có trọng số các điểm đã chuẩn hóa."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm trộn."""
        raise NotImplementedError

    def tune_weights(self, train_df, valid_df, grid: list) -> list:
        """Tìm trọng số tốt nhất trên validation."""
        raise NotImplementedError
