"""Item-based Collaborative Filtering. Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.config import COL_ITEM, COL_RATING, COL_USER, RELEVANT_THRESHOLD
from src.recommenders.base import BaseRecommender, rank_top_k


class ItemCFRecommender(BaseRecommender):
    """Gợi ý dựa trên độ tương đồng giữa các phim."""

    def __init__(self, k_neighbors: int = 50, sim: str = "cosine", implicit: bool = True,
                 threshold: float = RELEVANT_THRESHOLD):
        """sim: "cosine" | "pearson" | "jaccard".

        implicit=True : ma trận nhị phân, 1 nếu user thích phim (rating >= threshold), cùng đầu vào với model luật.
        implicit=False: dùng giá trị rating; cần cho "pearson" và predict().
        """
        super().__init__()
        if sim not in {"cosine", "pearson", "jaccard"}:
            raise ValueError(f"sim không hợp lệ: {sim}")
        if sim == "pearson" and implicit:
            raise ValueError("sim='pearson' cần implicit=False (dữ liệu nhị phân chỉ có một giá trị khác 0)")
        self.k_neighbors = k_neighbors
        self.sim = sim
        self.implicit = implicit
        self.threshold = threshold

        self.user_to_idx_: dict[int, int] = {}
        self.item_to_idx_: dict[int, int] = {}
        self.idx_to_item_: dict[int, int] = {}
        self.user_item_matrix_: sparse.csr_matrix | None = None
        self.item_sim_matrix_: sparse.csr_matrix | None = None
        self.global_mean_: float = 3.5

    def fit(self, train_df: pd.DataFrame):
        """Dựng ma trận user-item thưa và tính ma trận tương đồng phim-phim."""
        self.global_mean_ = float(train_df[COL_RATING].mean())
        self._build_user_seen(train_df)
        self.build_user_item_matrix(train_df)
        self.compute_item_similarity()
        return self

    def build_user_item_matrix(self, train_df: pd.DataFrame):
        """Tạo scipy.sparse CSR từ train_df. Mọi phim trong train đều có cột, kể cả phim chưa ai thích."""
        users = sorted(train_df[COL_USER].unique().tolist())
        items = sorted(train_df[COL_ITEM].unique().tolist())

        self.user_to_idx_ = {int(u): i for i, u in enumerate(users)}
        self.item_to_idx_ = {int(m): i for i, m in enumerate(items)}
        self.idx_to_item_ = {i: int(m) for m, i in self.item_to_idx_.items()}

        if self.implicit:
            train_df = train_df[train_df[COL_RATING] >= self.threshold]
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
        self._sim_by_col_ = self.item_sim_matrix_.tocsc()     # để lấy nhanh các cột ứng viên
        return self.item_sim_matrix_

    def _scores(self, user_vec: sparse.csr_matrix) -> np.ndarray:
        """Điểm của mọi phim = tổng độ tương đồng với các phim trong user_vec."""
        return user_vec.dot(self.item_sim_matrix_).toarray().ravel()

    def score_items(self, user_id: int) -> dict:
        """Điểm = tổng độ tương đồng với các phim user đã thích."""
        if user_id not in self.user_to_idx_:
            return {}
        scores = self._scores(self.user_item_matrix_[self.user_to_idx_[user_id]])
        return {self.idx_to_item_[i]: float(s) for i, s in enumerate(scores)}

    def score_candidates(self, user_id: int, items: list) -> dict:
        """Như score_items nhưng chỉ cộng trên các cột ứng viên."""
        if user_id not in self.user_to_idx_:
            return {m: 0.0 for m in items}
        known = [m for m in items if m in self.item_to_idx_]
        cols = [self.item_to_idx_[m] for m in known]
        user_vec = self.user_item_matrix_[self.user_to_idx_[user_id]]
        scores = user_vec.dot(self._sim_by_col_[:, cols]).toarray().ravel()
        return {**dict.fromkeys(items, 0.0), **dict(zip(known, scores.tolist()))}

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm, loại phim đã xem."""
        if user_id not in self.user_to_idx_:
            return []
        scores = self._scores(self.user_item_matrix_[self.user_to_idx_[user_id]])
        seen = [self.item_to_idx_[m] for m in self.user_seen_[user_id]] if exclude_seen else None
        return [self.idx_to_item_[int(i)] for i in rank_top_k(scores, k, seen)]

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """Gợi ý cho user mới từ danh sách phim đã thích."""
        idx = [self.item_to_idx_[m] for m in liked_items if m in self.item_to_idx_]
        if not idx:
            return []
        vec = sparse.csr_matrix((np.ones(len(idx), dtype=np.float32), ([0] * len(idx), idx)),
                                shape=(1, len(self.item_to_idx_)))
        return [self.idx_to_item_[int(i)] for i in rank_top_k(self._scores(vec), k, idx)]

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating bằng trung bình có trọng số các láng giềng. Chỉ có nghĩa khi implicit=False."""
        if self.implicit:
            raise NotImplementedError("predict() cần implicit=False")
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
