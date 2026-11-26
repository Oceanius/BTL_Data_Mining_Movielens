"""Matrix Factorization bằng SVD. Người phụ trách: E."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class SVDRecommender(BaseRecommender):
    """Phân rã ma trận user-item thành yếu tố tiềm ẩn."""

    def __init__(self, n_factors: int = 50, use_bias: bool = True):
        """Khởi tạo số nhân tố tiềm ẩn."""
        raise NotImplementedError

    def fit(self, train_df):
        """Trừ trung bình (user/item), phân rã bằng scipy.sparse.linalg.svds hoặc thư viện surprise."""
        raise NotImplementedError

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating = tích vô hướng nhân tố + bias, cắt trong [0.5, 5]."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Điểm dự đoán cho mọi phim chưa xem."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo rating dự đoán."""
        raise NotImplementedError

    def tune_n_factors(self, train_df, valid_df, grid: list) -> dict:
        """Chọn n_factors tốt nhất trên tập validation."""
        raise NotImplementedError
