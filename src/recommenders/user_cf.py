"""(Tùy chọn) User-based Collaborative Filtering. Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.config import COL_ITEM, COL_RATING, COL_USER
from src.recommenders.base import BaseRecommender


class UserCFRecommender(BaseRecommender):
    """Gợi ý dựa trên những user có sở thích giống nhau."""

    def __init__(self, k_neighbors: int = 50, sim: str = "cosine"):
        """Khởi tạo tham số."""
        if sim not in {"cosine", "pearson"}:
            raise ValueError(f"sim không hợp lệ: {sim}")
        self.k_neighbors = k_neighbors
        self.sim = sim

        self.user_to_idx_: dict[int, int] = {}
        self.item_to_idx_: dict[int, int] = {}
        self.idx_to_item_: dict[int, int] = {}
        self.user_item_matrix_: sparse.csr_matrix | None = None
        self.user_sim_matrix_: np.ndarray | None = None
        self.user_means_: np.ndarray | None = None
        self.global_mean_: float = 3.5

    def fit(self, train_df: pd.DataFrame):
        """Dựng ma trận và tính tương đồng user-user."""
        users = sorted(train_df[COL_USER].unique().tolist())
        items = sorted(train_df[COL_ITEM].unique().tolist())

        self.user_to_idx_ = {int(u): i for i, u in enumerate(users)}
        self.item_to_idx_ = {int(m): i for i, m in enumerate(items)}
        self.idx_to_item_ = {i: int(m) for m, i in self.item_to_idx_.items()}
        self.global_mean_ = float(train_df[COL_RATING].mean())

        row_idx = train_df[COL_USER].map(self.user_to_idx_).to_numpy()
        col_idx = train_df[COL_ITEM].map(self.item_to_idx_).to_numpy()
        vals = train_df[COL_RATING].to_numpy(dtype=np.float32)

        self.user_item_matrix_ = sparse.csr_matrix(
            (vals, (row_idx, col_idx)), shape=(len(users), len(items))
        )

        dense = self.user_item_matrix_.toarray().astype(np.float64)
        mask = dense != 0
        counts = mask.sum(axis=1)
        self.user_means_ = np.where(
            counts > 0, dense.sum(axis=1) / np.maximum(counts, 1), self.global_mean_
        )

        if self.sim == "pearson":
            centered = np.where(mask, dense - self.user_means_[:, None], 0.0)
            sim_mat = cosine_similarity(centered)
        else:
            sim_mat = cosine_similarity(self.user_item_matrix_, dense_output=True)

        np.fill_diagonal(sim_mat, 0.0)
        self.user_sim_matrix_ = sim_mat
        return self

    def score_items(self, user_id: int) -> dict:
        """Điểm phim = tổng có trọng số rating của các user láng giềng."""
        if user_id not in self.user_to_idx_:
            return {}
        u_idx = self.user_to_idx_[user_id]
        sims = self.user_sim_matrix_[u_idx]
        k = min(self.k_neighbors, max(1, len(sims) - 1))
        top_u = np.argpartition(sims, -k)[-k:]
        top_sims = np.maximum(sims[top_u], 0.0)

        neighbor_ratings = self.user_item_matrix_[top_u].toarray()
        scores = top_sims @ neighbor_ratings
        return {self.idx_to_item_[i]: float(scores[i]) for i in range(len(scores))}

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k, loại phim đã xem."""
        scores = self.score_items(user_id)
        if not scores:
            return []
        if exclude_seen and user_id in self.user_to_idx_:
            u_idx = self.user_to_idx_[user_id]
            for idx in self.user_item_matrix_[u_idx].indices:
                scores.pop(self.idx_to_item_[int(idx)], None)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in ranked[:k]]

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating (có chuẩn hóa theo mean của user)."""
        if user_id not in self.user_to_idx_ or movie_id not in self.item_to_idx_:
            return self.global_mean_

        u_idx = self.user_to_idx_[user_id]
        i_idx = self.item_to_idx_[movie_id]

        item_col = self.user_item_matrix_[:, i_idx].toarray().ravel()
        rated_users = np.where(item_col > 0)[0]
        if len(rated_users) == 0:
            return float(self.user_means_[u_idx])

        sims = self.user_sim_matrix_[u_idx, rated_users]
        if len(rated_users) > self.k_neighbors:
            top_pos = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors:]
            rated_users = rated_users[top_pos]
            sims = sims[top_pos]

        denom = np.sum(np.abs(sims))
        if denom == 0:
            return float(self.user_means_[u_idx])

        diffs = item_col[rated_users] - self.user_means_[rated_users]
        pred = self.user_means_[u_idx] + float(np.dot(sims, diffs) / denom)
        return float(np.clip(pred, 0.5, 5.0))