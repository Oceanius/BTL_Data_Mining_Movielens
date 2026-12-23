"""Mô hình lai. Người phụ trách: D + E.

Hai cách lai:
    - mode="blend"  : trộn điểm đã chuẩn hóa [0, 1] của nhiều model theo trọng số (vd luật + SVD).
    - mode="filter" : model thứ nhất (thường là luật) sinh tập ứng viên, model thứ hai xếp hạng ứng viên
                      (theo Kannout và cộng sự, 2022). Thiếu ứng viên thì bổ sung theo xếp hạng của model thứ hai.
                      Cách này giảm số phim phải chấm điểm cho mỗi user.
"""
from __future__ import annotations

from src.config import TOP_K
from src.recommenders.base import BaseRecommender


class HybridRecommender(BaseRecommender):
    """Trộn điểm của nhiều model (vd rule-based + SVD), hoặc lọc bằng luật rồi xếp hạng."""

    def __init__(self, models: list, weights: list | None = None, mode: str = "blend"):
        """models: danh sách BaseRecommender; weights: trọng số tương ứng (mode="blend").

        mode="filter" cần đúng 2 model: [model sinh ứng viên, model xếp hạng]; weights bị bỏ qua.
        """
        super().__init__()
        if mode not in ("blend", "filter"):
            raise ValueError("mode phải là 'blend' hoặc 'filter'")
        if mode == "filter" and len(models) != 2:
            raise ValueError("mode='filter' cần đúng 2 model: [sinh ứng viên, xếp hạng]")
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        if mode == "blend" and len(weights) != len(models):
            raise ValueError("Số trọng số phải bằng số model")
        self.models, self.weights, self.mode = list(models), list(weights), mode
        self.candidate_counts_: dict[int, int] = {}   # mode="filter": số ứng viên luật sinh ra cho từng user

    def fit(self, train_df):
        """Huấn luyện từng model con."""
        self._build_user_seen(train_df)
        for model in self.models:
            model.fit(train_df)
        self.candidate_counts_ = {}
        self.fallback_users_ = set()
        if self.mode == "filter":
            # Để evaluation tính fallback đúng cho từng k: số gợi ý lấy từ ứng viên của luật cho mỗi user,
            # và model xếp hạng đóng vai trò "fallback" khi luật không đủ ứng viên.
            self.rule_rec_counts_: dict[int, int] = {}
            self.fallback = self.models[1]
        return self

    @staticmethod
    def normalize_scores(scores: dict) -> dict:
        """Chuẩn hóa điểm về [0,1] (min-max) trước khi trộn. Mọi điểm bằng nhau thì cho 1."""
        if not scores:
            return {}
        lo, hi = min(scores.values()), max(scores.values())
        if hi - lo < 1e-12:
            return {item: 1.0 for item in scores}
        return {item: (s - lo) / (hi - lo) for item, s in scores.items()}

    def _safe_scores(self, model, user_id: int) -> dict:
        try:
            return model.score_items(user_id)
        except NotImplementedError:
            return {}

    def score_items(self, user_id: int) -> dict:
        """mode="blend": tổng có trọng số các điểm đã chuẩn hóa (phim vắng mặt ở model nào = 0 điểm ở đó).

        mode="filter": điểm của model xếp hạng, chỉ trên các phim do model sinh ứng viên đề xuất.
        """
        if self.mode == "filter":
            candidates = self._safe_scores(self.models[0], user_id)
            self.candidate_counts_[user_id] = len(candidates)
            if not candidates:
                return {}
            # Chỉ chấm điểm ứng viên của luật, không chấm toàn bộ catalog
            return self.models[1].score_candidates(user_id, list(candidates))

        total: dict = {}
        for model, w in zip(self.models, self.weights):
            for item, s in self.normalize_scores(self._safe_scores(model, user_id)).items():
                total[item] = total.get(item, 0.0) + w * s
        return total

    @staticmethod
    def _rank(scores: dict, k: int, exclude: set) -> list:
        ranked = sorted(((m, s) for m, s in scores.items() if m not in exclude), key=lambda x: (-x[1], x[0]))
        return [m for m, _ in ranked[:k]]

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        """Top-k theo điểm trộn (hoặc theo xếp hạng trong tập ứng viên ở mode="filter")."""
        seen = self.get_seen(user_id) if exclude_seen else set()
        recs = self._rank(self.score_items(user_id), k, seen)
        if self.mode == "filter":
            self.rule_rec_counts_[user_id] = len(recs)
        if self.mode == "filter" and len(recs) < k:
            # Luật không đủ ứng viên: bổ sung theo model xếp hạng, ghi nhận như fallback
            self.fallback_users_.add(user_id)
            have = set(recs) | seen
            for m in self.models[1].recommend(user_id, k=k + len(have), exclude_seen=exclude_seen):
                if len(recs) >= k:
                    break
                if m not in have:
                    recs.append(m)
                    have.add(m)
        return recs

    def tune_weights(self, train_df, valid_df, grid: list, k: int = TOP_K, metric: str = "ndcg") -> list:
        """Tìm trọng số tốt nhất trên validation (fit một lần trên train_df, thử từng bộ trọng số).

        Trả về bộ trọng số tốt nhất và gán luôn vào self.weights.
        """
        from src.evaluation import evaluate_model

        self.fit(train_df)
        best_w, best_score = self.weights, float("-inf")
        for w in grid:
            if len(w) != len(self.models):
                raise ValueError("Mỗi bộ trọng số trong grid phải có đủ số phần tử bằng số model")
            self.weights = list(w)
            score = evaluate_model(self, train_df, valid_df, k=k, rating_metrics=False)[metric]
            if score > best_score:
                best_w, best_score = list(w), score
        self.weights = best_w
        return best_w
