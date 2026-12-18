"""Baseline ngẫu nhiên (mốc dưới cùng). Người phụ trách: E."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COL_ITEM, SEED
from src.recommenders.base import BaseRecommender


class RandomRecommender(BaseRecommender):
    """Gợi ý ngẫu nhiên k phim chưa xem. Cố định seed theo user để kết quả tái lập được."""

    def __init__(self, seed: int = SEED):
        super().__init__()
        self.seed = seed
        self.items_: np.ndarray = np.array([])

    def fit(self, train_df: pd.DataFrame) -> "RandomRecommender":
        self._build_user_seen(train_df)
        self.items_ = np.sort(train_df[COL_ITEM].unique())
        return self

    def score_items(self, user_id: int) -> dict:
        rng = np.random.default_rng(self.seed + int(user_id))
        return dict(zip(self.items_.tolist(), rng.random(len(self.items_)).tolist()))

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        seen = self.get_seen(user_id) if exclude_seen else set()
        rng = np.random.default_rng(self.seed + int(user_id))
        order = rng.permutation(self.items_)
        return [int(m) for m in order if m not in seen][:k]
