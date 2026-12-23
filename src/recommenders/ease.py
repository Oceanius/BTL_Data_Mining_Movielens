"""EASE: mô hình tuyến tính item-item có nghiệm đóng (Steck, WWW 2019). Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import COL_ITEM, COL_RATING, COL_USER, RELEVANT_THRESHOLD
from src.recommenders.base import BaseRecommender, rank_top_k


class EASERecommender(BaseRecommender):
    """Học ma trận trọng số B (phim x phim, đường chéo = 0) sao cho X ≈ X·B, có phạt L2.

    X là ma trận nhị phân user-phim (1 = thích). Với P = (XᵀX + λI)⁻¹ thì B_ij = -P_ij / P_jj (i ≠ j).
    Điểm của phim j cho một user = tổng B_ij trên các phim i user đã thích.
    """

    def __init__(self, reg: float = 250.0, threshold: float = RELEVANT_THRESHOLD):
        """reg: hệ số phạt λ; threshold: ngưỡng rating coi là thích."""
        super().__init__()
        self.reg = reg
        self.threshold = threshold
        self.item_to_idx_: dict[int, int] = {}
        self.items_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self._liked: dict[int, np.ndarray] = {}

    def fit(self, train_df: pd.DataFrame) -> "EASERecommender":
        """Dựng X từ các rating >= threshold và giải nghiệm đóng."""
        self._build_user_seen(train_df)
        self.items_ = np.sort(train_df[COL_ITEM].unique())
        self.item_to_idx_ = {int(m): i for i, m in enumerate(self.items_)}

        liked = train_df[train_df[COL_RATING] >= self.threshold]
        rows, users = pd.factorize(liked[COL_USER])
        cols = liked[COL_ITEM].map(self.item_to_idx_).to_numpy(dtype=int)
        x = sparse.csr_matrix((np.ones(len(liked)), (rows, cols)), shape=(len(users), len(self.items_)))
        self._liked = {int(u): x.indices[x.indptr[i]:x.indptr[i + 1]] for i, u in enumerate(users)}

        gram = (x.T @ x).toarray()
        gram[np.diag_indices_from(gram)] += self.reg
        p = np.linalg.inv(gram)
        b = -p / np.diag(p)                  # chia cột j cho P_jj
        np.fill_diagonal(b, 0.0)
        self.weights_ = b.astype(np.float32)
        return self

    def _scores(self, liked_idx) -> np.ndarray:
        return self.weights_[liked_idx].sum(axis=0)

    def score_items(self, user_id: int) -> dict:
        """Điểm của mọi phim; user chưa thích phim nào trong train thì trả rỗng."""
        liked = self._liked.get(user_id)
        if liked is None:
            return {}
        return dict(zip(self.items_.tolist(), self._scores(liked).tolist()))

    def score_candidates(self, user_id: int, items: list) -> dict:
        """Điểm của riêng các phim ứng viên (chỉ đọc các cột tương ứng của B)."""
        liked = self._liked.get(user_id)
        known = [m for m in items if m in self.item_to_idx_]
        out = dict.fromkeys(items, 0.0)
        if liked is not None and known:
            cols = [self.item_to_idx_[m] for m in known]
            out.update(zip(known, self.weights_[np.ix_(liked, cols)].sum(axis=0).tolist()))
        return out

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm, loại phim đã xem."""
        liked = self._liked.get(user_id)
        if liked is None:
            return []
        seen = [self.item_to_idx_[m] for m in self.user_seen_[user_id]] if exclude_seen else None
        return self.items_[rank_top_k(self._scores(liked), k, seen)].tolist()

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """Gợi ý cho user mới từ danh sách phim đã thích."""
        idx = [self.item_to_idx_[m] for m in liked_items if m in self.item_to_idx_]
        if not idx:
            return []
        return self.items_[rank_top_k(self._scores(idx), k, idx)].tolist()
