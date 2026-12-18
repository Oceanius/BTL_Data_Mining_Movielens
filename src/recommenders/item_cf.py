"""Item-based Collaborative Filtering. Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.config import COL_ITEM, COL_RATING, COL_USER
from src.recommenders.base import BaseRecommender


class ItemCFRecommender(BaseRecommender):
    """Gợi ý dựa trên độ tương đồng giữa các phim."""

    def __init__(self, k_neighbors: int = 50, sim: str = "cosine", implicit: bool = True):
        """sim: "cosine" | "pearson" | "jaccard"; implicit=True dùng nhị phân thích/không."""
        if sim not in {"cosine", "pearson", "jaccard"}:
            raise ValueError(f"sim không hợp lệ: {sim}")
        self.k_neighbors = k_neighbors
        self.sim = sim
        self.implicit = implicit

        self.user_to_idx_: dict[int, int] = {}
        self.item_to_idx_: dict[int, int] = {}
        self.idx_to_item_: dict[int, int] = {}
        self.user_item_matrix_: sparse.csr_matrix | None = None
        self.item_sim_matrix_: sparse.csr_matrix | None = None
        self.global_mean_: float = 3.5

    def fit(self, train_df: pd.DataFrame):
        """Dựng ma trận user-item thưa và tính ma trận tương đồng phim-phim."""
        self.global_mean_ = float(train_df[COL_RATING].mean())
        self.build_user_item_matrix(train_df)
        self.compute_item_similarity()
        return self

    def build_user_item_matrix(self, train_df: pd.DataFrame):
        """Tạo scipy.sparse CSR từ train_df."""
        users = sorted(train_df[COL_USER].unique().tolist())
        items = sorted(train_df[COL_ITEM].unique().tolist())

        self.user_to_idx_ = {int(u): i for i, u in enumerate(users)}
        self.item_to_idx_ = {int(m): i for i, m in enumerate(items)}
        self.idx_to_item_ = {i: int(m) for m, i in self.item_to_idx_.items()}

        row_idx = train_df[COL_USER].map(self.user_to_idx_).to_numpy()
        col_idx = train_df[COL_ITEM].map(self.item_to_idx_).to_numpy()
        values = (
            np.ones(len(train_df), dtype=np.float32)
            if self.implicit
            else train_df[COL_RATING].to_numpy(dtype=np.float32)
        )

        self.user_item_matrix_ = sparse.csr_matrix(
            (values, (row_idx, col_idx)),
            shape=(len(users), len(items)),
        )
        return self.user_item_matrix_

    def compute_item_similarity(self):
        """Tính similarity và chỉ giữ k láng giềng gần nhất của mỗi phim."""
        item_user = self.user_item_matrix_.T.tocsr()  # (n_items, n_users)
        n_items = item_user.shape[0]

        if self.sim == "cosine":
            sim_dense = cosine_similarity(item_user, dense_output=True)
        elif self.sim == "pearson":
            dense = item_user.toarray().astype(np.float64)
            # Trừ trung bình của từng item trên các giá trị khác 0
            mask = dense != 0
            counts = mask.sum(axis=1, keepdims=True)
            means = np.divide(dense.sum(axis=1, keepdims=True), counts, where=counts > 0)
            centered = np.where(mask, dense - means, 0.0)
            sim_dense = cosine_similarity(centered)
        else:  # jaccard
            binary = (item_user > 0).astype(np.float32)
            intersection = (binary @ binary.T).toarray()
            row_sums = np.asarray(binary.sum(axis=1)).ravel()
            union = row_sums[:, None] + row_sums[None, :] - intersection
            sim_dense = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

        np.fill_diagonal(sim_dense, 0.0)

        # Chỉ giữ top-k láng giềng gần nhất cho mỗi phim
        k = min(self.k_neighbors, max(1, n_items - 1))
        rows, cols, data = [], [], []
        for i in range(n_items):
            row = sim_dense[i]
            top_idx = np.argpartition(row, -k)[-k:]
            for j in top_idx:
                if row[j] > 0:
                    rows.append(i)
                    cols.append(int(j))
                    data.append(float(row[j]))

        self.item_sim_matrix_ = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_items, n_items), dtype=np.float32
        )
        return self.item_sim_matrix_

    def score_items(self, user_id: int) -> dict:
        """Điểm = tổng độ tương đồng với các phim user đã thích."""
        if user_id not in self.user_to_idx_:
            return {}
        u_idx = self.user_to_idx_[user_id]
        user_vec = self.user_item_matrix_[u_idx]  # (1, n_items)
        scores = user_vec.dot(self.item_sim_matrix_).toarray().ravel()
        return {self.idx_to_item_[i]: float(scores[i]) for i in range(len(scores))}

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm, loại phim đã xem."""
        scores = self.score_items(user_id)
        if not scores:
            return []

        if exclude_seen and user_id in self.user_to_idx_:
            u_idx = self.user_to_idx_[user_id]
            seen_idx = self.user_item_matrix_[u_idx].indices
            for idx in seen_idx:
                scores.pop(self.idx_to_item_[int(idx)], None)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in ranked[:k]]

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating bằng trung bình có trọng số các láng giềng."""
        if user_id not in self.user_to_idx_ or movie_id not in self.item_to_idx_:
            return self.global_mean_

        u_idx = self.user_to_idx_[user_id]
        i_idx = self.item_to_idx_[movie_id]

        user_row = self.user_item_matrix_[u_idx]
        sim_row = self.item_sim_matrix_[i_idx]

        # Tìm các phim user đã đánh giá và nằm trong tập láng giềng của movie_id
        rated_items = user_row.indices
        rated_vals = user_row.data
        sim_vals = np.asarray(sim_row[:, rated_items].todense()).ravel()

        denom = np.sum(np.abs(sim_vals))
        if denom == 0:
            return self.global_mean_
        pred = float(np.dot(sim_vals, rated_vals) / denom)
        return float(np.clip(pred, 0.5, 5.0))

    def similar_items(self, movie_id: int, n: int = 10) -> list:
        """n phim giống nhất (dùng cho demo "phim tương tự")."""
        if movie_id not in self.item_to_idx_:
            return []
        i_idx = self.item_to_idx_[movie_id]
        row = self.item_sim_matrix_[i_idx]
        pairs = [(self.idx_to_item_[int(idx)], float(val)) for idx, val in zip(row.indices, row.data)]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in pairs[:n]]
