"""Matrix Factorization bằng SVD. Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from src.config import COL_ITEM, COL_RATING, COL_USER
from src.recommenders.base import BaseRecommender, rank_top_k


class SVDRecommender(BaseRecommender):
    """Phân rã ma trận user-item thành yếu tố tiềm ẩn."""

    def __init__(self, n_factors: int = 50, use_bias: bool = True):
        """n_factors: số nhân tố tiềm ẩn.

        use_bias=True : trừ trung bình của user trên các ô có rating rồi mới phân rã.
        use_bias=False: phân rã thẳng ma trận rating, ô trống = 0 (PureSVD, Cremonesi và cộng sự, 2010).
        """
        super().__init__()
        self.n_factors = n_factors
        self.use_bias = use_bias

        self.user_to_idx_: dict[int, int] = {}
        self.item_to_idx_: dict[int, int] = {}
        self.idx_to_item_: dict[int, int] = {}
        self.user_seen_: dict[int, set[int]] = {}
        self.global_mean_: float = 3.5
        self.user_means_: np.ndarray | None = None
        self.pred_matrix_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame):
        """Trừ trung bình (user/item), phân rã bằng scipy.sparse.linalg.svds."""
        users = sorted(train_df[COL_USER].unique().tolist())
        items = sorted(train_df[COL_ITEM].unique().tolist())

        self.user_to_idx_ = {int(u): i for i, u in enumerate(users)}
        self.item_to_idx_ = {int(m): i for i, m in enumerate(items)}
        self.idx_to_item_ = {i: int(m) for m, i in self.item_to_idx_.items()}
        self.user_seen_ = (
            train_df.groupby(COL_USER)[COL_ITEM]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )
        self.global_mean_ = float(train_df[COL_RATING].mean())

        n_users, n_items = len(users), len(items)
        R = np.zeros((n_users, n_items), dtype=np.float64)
        mask = np.zeros((n_users, n_items), dtype=bool)

        # Gán vector hóa thay cho itertuples (tên cột lấy từ config)
        u_idx = train_df[COL_USER].map(self.user_to_idx_).to_numpy()
        m_idx = train_df[COL_ITEM].map(self.item_to_idx_).to_numpy()
        R[u_idx, m_idx] = train_df[COL_RATING].to_numpy(dtype=np.float64)
        mask[u_idx, m_idx] = True

        if self.use_bias:
            counts = mask.sum(axis=1)
            self.user_means_ = np.where(
                counts > 0, R.sum(axis=1) / np.maximum(counts, 1), self.global_mean_
            )
            R_centered = np.where(mask, R - self.user_means_[:, None], 0.0)
        else:
            self.user_means_ = np.zeros(n_users, dtype=np.float64)
            R_centered = R

        # k cho svds phải nhỏ hơn min(n_users, n_items)
        max_k = min(n_users, n_items) - 1
        if max_k < 1:
            self.pred_matrix_ = np.full((n_users, n_items), self.global_mean_)
            return self

        k = min(self.n_factors, max_k)
        U, sigma, Vt = svds(R_centered, k=k)
        sigma_diag = np.diag(sigma)

        recon = U @ sigma_diag @ Vt
        if self.use_bias:
            recon = recon + self.user_means_[:, None]

        # Giữ điểm chưa cắt: xếp hạng trên điểm đã cắt ở 5.0 sẽ tạo nhiều phim đồng hạng ở đầu danh sách
        self.pred_matrix_ = recon.astype(np.float32)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Dự đoán rating = tích vô hướng nhân tố + bias, cắt trong [0.5, 5]."""
        if user_id not in self.user_to_idx_ or movie_id not in self.item_to_idx_:
            return self.global_mean_
        u_idx = self.user_to_idx_[user_id]
        i_idx = self.item_to_idx_[movie_id]
        return float(np.clip(self.pred_matrix_[u_idx, i_idx], 0.5, 5.0))

    def score_items(self, user_id: int) -> dict:
        """Điểm (chưa cắt) cho mọi phim."""
        if user_id not in self.user_to_idx_:
            return {}
        u_idx = self.user_to_idx_[user_id]
        scores = self.pred_matrix_[u_idx]
        return {self.idx_to_item_[i]: float(scores[i]) for i in range(len(scores))}

    def score_candidates(self, user_id: int, items: list) -> dict:
        """Tra điểm của riêng các phim ứng viên."""
        if user_id not in self.user_to_idx_:
            return {m: 0.0 for m in items}
        row = self.pred_matrix_[self.user_to_idx_[user_id]]
        return {m: float(row[self.item_to_idx_[m]]) if m in self.item_to_idx_ else 0.0 for m in items}

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm dự đoán chưa cắt."""
        if user_id not in self.user_to_idx_:
            return []
        seen = [self.item_to_idx_[m] for m in self.user_seen_[user_id]] if exclude_seen else None
        top = rank_top_k(self.pred_matrix_[self.user_to_idx_[user_id]], k, seen)
        return [self.idx_to_item_[int(i)] for i in top]

    def tune_n_factors(self, train_df: pd.DataFrame, valid_df: pd.DataFrame, grid: list) -> dict:
        """Chọn n_factors tốt nhất trên tập validation (theo RMSE)."""
        results: dict[int, float] = {}
        best_k = grid[0]
        best_rmse = float("inf")

        for k in grid:
            model = SVDRecommender(n_factors=k, use_bias=self.use_bias).fit(train_df)
            preds = [
                model.predict(int(u), int(m))
                for u, m in zip(valid_df[COL_USER], valid_df[COL_ITEM])
            ]
            actuals = valid_df[COL_RATING].to_numpy(dtype=np.float64)
            rmse = float(np.sqrt(np.mean((actuals - np.array(preds)) ** 2)))
            results[k] = rmse
            if rmse < best_rmse:
                best_rmse = rmse
                best_k = k

        self.n_factors = best_k
        return {"best_n_factors": best_k, "best_rmse": best_rmse, "scores": results}
