"""(Tùy chọn) User-based Collaborative Filtering. Người phụ trách: E."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class UserCFRecommender(BaseRecommender):
    """Gợi ý dựa trên những user có sở thích giống nhau."""

    def __init__(self, k_neighbors: int = 50, sim: str = "cosine"):
        """Khởi tạo tham số."""
        raise NotImplementedError

    def fit(self, train_df):
        """Dựng ma trận và tính tương đồng user-user."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Điểm phim = tổng có trọng số rating của các user láng giềng."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k, loại phim đã xem."""
        raise NotImplementedError

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating (có chuẩn hóa theo mean của user)."""
        raise NotImplementedError
