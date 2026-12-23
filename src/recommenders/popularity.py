"""Baseline: gợi ý theo độ phổ biến. Người phụ trách: E."""
from __future__ import annotations

import pandas as pd

from src.config import COL_ITEM, COL_RATING, COL_USER, RELEVANT_THRESHOLD
from src.recommenders.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Gợi ý top phim phổ biến cho mọi user; cũng là fallback cho model khác."""

    def __init__(self, strategy: str = "bayesian", min_votes: int = 20,
                 threshold: float = RELEVANT_THRESHOLD):
        """strategy: "likes" (số lượt thích, rating >= threshold), "count" (số lượt đánh giá),
        "mean" (rating TB) hoặc "bayesian" (trung bình có damping).

        Đánh giá top-N dùng "likes" để cùng định nghĩa "thích" với các model khác.
        """
        if strategy not in ["likes", "count", "mean", "bayesian"]:
            raise ValueError(f"Chiến lược {strategy} không hợp lệ.")
        self.strategy = strategy
        self.min_votes = min_votes
        self.threshold = threshold
        self.item_scores_: dict[int, float] = {}
        self.ranked_items_: list[int] = []
        self.user_seen_: dict[int, set[int]] = {}

    def fit(self, train_df: pd.DataFrame):
        """Tính điểm phổ biến của từng phim và sắp xếp sẵn."""
        stats = train_df.groupby(COL_ITEM)[COL_RATING].agg(["count", "mean"])
        global_mean = float(train_df[COL_RATING].mean())
        m = self.min_votes

        if self.strategy == "likes":
            scores = (train_df[COL_RATING] >= self.threshold).groupby(train_df[COL_ITEM]).sum().astype(float)
        elif self.strategy == "count":
            scores = stats["count"].astype(float)
        elif self.strategy == "mean":
            filtered = stats[stats["count"] >= m]
            if filtered.empty:
                filtered = stats
            scores = filtered["mean"].astype(float)
        else:  # bayesian (IMDB weighted rating)
            v = stats["count"]
            r = stats["mean"]
            scores = (v / (v + m)) * r + (m / (v + m)) * global_mean

        scores = scores.sort_values(ascending=False, kind="stable")
        self.item_scores_ = {int(mid): float(sc) for mid, sc in scores.items()}
        self.ranked_items_ = list(self.item_scores_.keys())
        self.user_seen_ = (
            train_df.groupby(COL_USER)[COL_ITEM]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )
        return self

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Lấy top phim chưa xem theo bảng xếp hạng."""
        seen = self.user_seen_.get(user_id, set()) if exclude_seen else set()
        recs = [mid for mid in self.ranked_items_ if mid not in seen]
        return recs[:k]

    def score_items(self, user_id: int) -> dict:
        """Trả về điểm phổ biến của mọi phim."""
        return dict(self.item_scores_)

    def top_movies(self, n: int = 10) -> list:
        """Top n phim toàn cục (dùng cho cold-start user mới)."""
        return self.ranked_items_[:n]

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """Top phim phổ biến, bỏ các phim người dùng đã chọn."""
        chosen = set(liked_items)
        return [m for m in self.ranked_items_ if m not in chosen][:k]
