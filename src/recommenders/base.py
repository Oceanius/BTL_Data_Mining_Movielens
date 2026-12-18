"""Interface chung cho mọi model khuyến nghị. Người phụ trách: A. KHÔNG đổi chữ ký hàm khi chưa thống nhất với cả nhóm."""
from __future__ import annotations

import pandas as pd

from src.config import COL_ITEM, COL_USER


class BaseRecommender:
    """Lớp cha trừu tượng; mọi model kế thừa và cài fit/recommend."""

    def __init__(self) -> None:
        self.user_seen_: dict[int, set] = {}
        self.fallback_users_: set[int] = set()

    def _build_user_seen(self, train_df: pd.DataFrame) -> dict[int, set]:
        """Xây dựng từ điển {user_id: set(movie_id)} từ tập train."""
        self.user_seen_ = (
            train_df.groupby(COL_USER)[COL_ITEM]
            .apply(set)
            .to_dict()
        )
        return self.user_seen_

    def fit(self, train_df: pd.DataFrame) -> "BaseRecommender":
        """Huấn luyện từ train (cột chuẩn user_id, movie_id, rating, timestamp). Trả về self."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Trả về danh sách k movie_id gợi ý theo thứ hạng giảm dần."""
        raise NotImplementedError

    def score_items(self, user_id: int) -> dict:
        """(Tùy chọn) Trả về {movie_id: điểm} cho mọi phim; Hybrid dùng để trộn điểm."""
        raise NotImplementedError

    def predict(self, user_id: int, movie_id: int) -> float:
        """(Tùy chọn) Dự đoán rating; chỉ model dự đoán rating (SVD, CF) cài."""
        raise NotImplementedError

    def get_seen(self, user_id: int) -> set:
        """Tập phim user đã xem trong train (dùng chung để loại khỏi gợi ý)."""
        # getattr: lớp con quên gọi super().__init__() thì vẫn không lỗi
        return set(getattr(self, "user_seen_", {}).get(user_id, set()))

    def used_fallback(self, user_id: int) -> bool:
        """(Tùy chọn) Kiểm tra user có rơi vào fallback khi gợi ý hay không."""
        return user_id in getattr(self, "fallback_users_", set())

    def recommend_from_items(self, liked_items: list, k: int = 10) -> list:
        """(Tùy chọn) Gợi ý từ danh sách phim người dùng chọn; dùng cho demo với user mới."""
        raise NotImplementedError
