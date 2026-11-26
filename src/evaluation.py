"""Bước 8: Đánh giá mô hình khuyến nghị. Người phụ trách: A."""
from __future__ import annotations

import pandas as pd
from src.recommenders.base import BaseRecommender

# ---- Metric xếp hạng (cho 1 user) ----


def precision_at_k(recs: list, relevant: set, k: int) -> float:
    """Tỉ lệ gợi ý đúng trong top-k."""
    raise NotImplementedError


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    """Tỉ lệ phim user thích được tìm thấy trong top-k."""
    raise NotImplementedError


def hit_rate_at_k(recs: list, relevant: set, k: int) -> float:
    """1 nếu top-k có ít nhất một phim đúng, ngược lại 0."""
    raise NotImplementedError


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    """NDCG@k, có xét thứ hạng của gợi ý đúng."""
    raise NotImplementedError


def average_precision_at_k(recs: list, relevant: set, k: int) -> float:
    """AP@k cho một user (lấy trung bình ra MAP)."""
    raise NotImplementedError

# ---- Metric dự đoán rating ----


def rmse(y_true, y_pred) -> float:
    """Căn sai số bình phương trung bình."""
    raise NotImplementedError


def mae(y_true, y_pred) -> float:
    """Sai số tuyệt đối trung bình."""
    raise NotImplementedError

# ---- Metric toàn hệ thống ----


def coverage(all_recs: list, n_items: int) -> float:
    """Tỉ lệ phim trong catalog được gợi ý ít nhất một lần."""
    raise NotImplementedError


def novelty(all_recs: list, item_popularity: dict) -> float:
    """Độ ít phổ biến trung bình của phim được gợi ý (dựa trên -log2 popularity)."""
    raise NotImplementedError


def diversity(all_recs: list, item_similarity) -> float:
    """Độ đa dạng trong mỗi danh sách (1 - độ tương đồng trung bình các cặp)."""
    raise NotImplementedError


def fallback_rate(model: BaseRecommender, users: list) -> float:
    """Tỉ lệ user mà model phải dùng fallback (dành cho AssocRuleRecommender)."""
    raise NotImplementedError

# ---- Chạy đánh giá ----


def get_relevant_items(test: pd.DataFrame, threshold: float = 4.0) -> dict:
    """Với mỗi user, tập phim rating >= threshold trong test (ground truth)."""
    raise NotImplementedError


def evaluate_model(model: BaseRecommender, train: pd.DataFrame, test: pd.DataFrame, k: int = 10) -> dict:
    """Chạy mọi metric cho một model, trả về dict kết quả."""
    raise NotImplementedError


def compare_models(models: list, train: pd.DataFrame, test: pd.DataFrame, ks: list | None = None) -> pd.DataFrame:
    """Huấn luyện/đánh giá nhiều model, trả về bảng so sánh theo từng k."""
    raise NotImplementedError


def evaluate_by_user_group(model: BaseRecommender, train: pd.DataFrame, test: pd.DataFrame, bins: list, k: int = 10) -> pd.DataFrame:
    """Đánh giá theo nhóm user ít/vừa/nhiều lịch sử (phân tích cold-start)."""
    raise NotImplementedError
