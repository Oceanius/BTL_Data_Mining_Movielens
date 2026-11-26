"""Item-based Collaborative Filtering. Người phụ trách: E."""
from __future__ import annotations

from src.recommenders.base import BaseRecommender


class ItemCFRecommender(BaseRecommender):
    """Gợi ý dựa trên độ tương đồng giữa các phim."""

    def __init__(self, k_neighbors: int = 50, sim: str = "cosine", implicit: bool = True):
        """sim: "cosine" | "pearson" | "jaccard"; implicit=True dùng nhị phân thích/không."""
        raise NotImplementedError

    def fit(self, train_df):
        """Dựng ma trận user-item thưa và tính ma trận tương đồng phim-phim."""
        raise NotImplementedError

    def build_user_item_matrix(self, train_df):
        """Tạo scipy.sparse CSR từ train_df."""
        raise NotImplementedError

    def compute_item_similarity(self):
        """Tính similarity và chỉ giữ k láng giềng gần nhất của mỗi phim."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """Điểm = tổng độ tương đồng với các phim user đã thích."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm, loại phim đã xem."""
        raise NotImplementedError

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating bằng trung bình có trọng số các láng giềng."""
        raise NotImplementedError

    def similar_items(self, movie_id: int, n: int = 10) -> list:
        """n phim giống nhất (dùng cho demo "phim tương tự")."""
        raise NotImplementedError
