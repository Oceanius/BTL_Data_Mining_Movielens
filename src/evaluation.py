"""Bước 8: Đánh giá mô hình khuyến nghị. Người phụ trách: A."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.config import (
    COL_ITEM,
    COL_RATING,
    COL_USER,
    EVAL_USER_BINS,
    RELEVANT_THRESHOLD,
    TOP_K,
    TOP_K_LIST,
)
from src.recommenders.base import BaseRecommender

# ---- Metric xếp hạng (cho 1 user) ----


def precision_at_k(recs: list, relevant: set, k: int) -> float:
    """Tỉ lệ gợi ý đúng trong top-k."""
    if k <= 0 or not recs:
        return 0.0
    top_k = recs[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    """Tỉ lệ phim user thích được tìm thấy trong top-k."""
    if k <= 0 or not relevant or not recs:
        return 0.0
    top_k = recs[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def hit_rate_at_k(recs: list, relevant: set, k: int) -> float:
    """1 nếu top-k có ít nhất một phim đúng, ngược lại 0."""
    if k <= 0 or not recs or not relevant:
        return 0.0
    return 1.0 if any(item in relevant for item in recs[:k]) else 0.0


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    """NDCG@k, có xét thứ hạng của gợi ý đúng."""
    if k <= 0 or not recs or not relevant:
        return 0.0
    top_k = recs[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, item in enumerate(top_k)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recs: list, relevant: set, k: int) -> float:
    """AP@k cho một user (lấy trung bình ra MAP)."""
    if k <= 0 or not recs or not relevant:
        return 0.0
    top_k = recs[:k]
    hits = 0
    score = 0.0
    for idx, item in enumerate(top_k, start=1):
        if item in relevant:
            hits += 1
            score += hits / idx
    denom = min(len(relevant), k)
    return score / denom if denom > 0 else 0.0


# ---- Metric dự đoán rating ----


def rmse(y_true, y_pred) -> float:
    """Căn sai số bình phương trung bình."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def mae(y_true, y_pred) -> float:
    """Sai số tuyệt đối trung bình."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_t - y_p)))


# ---- Metric toàn hệ thống ----


def coverage(all_recs: list, n_items: int) -> float:
    """Tỉ lệ phim trong catalog được gợi ý ít nhất một lần."""
    if n_items <= 0 or not all_recs:
        return 0.0
    recommended_items = {item for recs in all_recs for item in recs}
    return min(len(recommended_items) / n_items, 1.0)


def novelty(all_recs: list, item_popularity: dict) -> float:
    """Độ ít phổ biến trung bình của phim được gợi ý (dựa trên -log2 popularity)."""
    if not all_recs or not item_popularity:
        return 0.0

    max_val = max(item_popularity.values())
    if max_val > 1.0:
        total = sum(item_popularity.values())
        probs = {k: v / total for k, v in item_popularity.items() if total > 0}
    else:
        probs = item_popularity

    scores = []
    for recs in all_recs:
        for item in recs:
            p = probs.get(item, 0.0)
            if p > 0:
                scores.append(-math.log2(p))
    return float(np.mean(scores)) if scores else 0.0


def _lookup_similarity(item_similarity, item_a, item_b) -> float:
    """Tra cứu độ tương đồng giữa 2 item từ DataFrame, dict hoặc callable."""
    if isinstance(item_similarity, pd.DataFrame):
        if item_a in item_similarity.index and item_b in item_similarity.columns:
            return float(item_similarity.loc[item_a, item_b])
        return 0.0
    if isinstance(item_similarity, dict):
        if (item_a, item_b) in item_similarity:
            return float(item_similarity[(item_a, item_b)])
        if item_a in item_similarity and isinstance(item_similarity[item_a], dict):
            return float(item_similarity[item_a].get(item_b, 0.0))
        return 0.0
    if callable(item_similarity):
        return float(item_similarity(item_a, item_b))
    raise TypeError("item_similarity phải là DataFrame, dict hoặc callable.")


def diversity(all_recs: list, item_similarity) -> float:
    """Độ đa dạng trong mỗi danh sách (1 - độ tương đồng trung bình các cặp)."""
    if not all_recs:
        return 0.0

    list_diversities = []
    for recs in all_recs:
        n = len(recs)
        if n < 2:
            continue
        pair_dists = [
            1.0 - _lookup_similarity(item_similarity, recs[i], recs[j])
            for i in range(n)
            for j in range(i + 1, n)
        ]
        list_diversities.append(float(np.mean(pair_dists)))
    return float(np.mean(list_diversities)) if list_diversities else 0.0


def fallback_rate(model: BaseRecommender, users: list) -> float:
    """Tỉ lệ user mà model phải dùng fallback (dành cho AssocRuleRecommender)."""
    if not users:
        return 0.0
    if hasattr(model, "used_fallback"):
        count = sum(1 for u in users if model.used_fallback(u))
        return count / len(users)
    if hasattr(model, "fallback_users_"):
        count = sum(1 for u in users if u in model.fallback_users_)
        return count / len(users)
    return 0.0


# ---- Chạy đánh giá ----


def get_relevant_items(test: pd.DataFrame, threshold: float = RELEVANT_THRESHOLD) -> dict:
    """Với mỗi user, tập phim rating >= threshold trong test (ground truth)."""
    liked = test[test[COL_RATING] >= threshold]
    return liked.groupby(COL_USER)[COL_ITEM].apply(set).to_dict()


def _compute_ranking_metrics(
    model: BaseRecommender,
    eval_users: list,
    relevant_map: dict,
    k: int,
) -> tuple[dict, list]:
    """Tính trung bình các ranking metric và trả về (metrics_dict, all_recs)."""
    precisions, recalls, hit_rates, ndcgs, aps = [], [], [], [], []
    all_recs = []

    for user_id in eval_users:
        rel = relevant_map[user_id]
        recs = model.recommend(user_id, k=k, exclude_seen=True)
        all_recs.append(recs)
        precisions.append(precision_at_k(recs, rel, k))
        recalls.append(recall_at_k(recs, rel, k))
        hit_rates.append(hit_rate_at_k(recs, rel, k))
        ndcgs.append(ndcg_at_k(recs, rel, k))
        aps.append(average_precision_at_k(recs, rel, k))

    metrics = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "hit_rate": float(np.mean(hit_rates)) if hit_rates else 0.0,
        "ndcg": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "map": float(np.mean(aps)) if aps else 0.0,
    }
    return metrics, all_recs


def _evaluate_rating_predictions(model: BaseRecommender, test: pd.DataFrame) -> tuple[float, float]:
    """Tính RMSE và MAE nếu model hỗ trợ predict(), ngược lại trả (nan, nan)."""
    if test.empty:
        return float("nan"), float("nan")

    y_true = test[COL_RATING].tolist()
    y_pred = []
    try:
        for user_id, movie_id in zip(test[COL_USER], test[COL_ITEM]):
            y_pred.append(model.predict(int(user_id), int(movie_id)))
    except NotImplementedError:
        return float("nan"), float("nan")

    return rmse(y_true, y_pred), mae(y_true, y_pred)


def evaluate_model(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = TOP_K,
) -> dict:
    """Chạy mọi metric cho một model, trả về dict kết quả."""
    relevant_map = get_relevant_items(test, threshold=RELEVANT_THRESHOLD)
    eval_users = [u for u, rel in relevant_map.items() if len(rel) > 0]

    ranking_metrics, all_recs = _compute_ranking_metrics(
        model, eval_users, relevant_map, k
    )

    n_items = int(train[COL_ITEM].nunique())
    item_pop = (train[COL_ITEM].value_counts() / len(train)).to_dict() if len(train) > 0 else {}
    rmse_val, mae_val = _evaluate_rating_predictions(model, test)

    return {
        "k": k,
        "n_eval_users": len(eval_users),
        **ranking_metrics,
        "coverage": coverage(all_recs, n_items),
        "novelty": novelty(all_recs, item_pop),
        "fallback_rate": fallback_rate(model, eval_users),
        "rmse": rmse_val,
        "mae": mae_val,
    }


def compare_models(
    models: list,
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks: list | None = None,
) -> pd.DataFrame:
    """Huấn luyện/đánh giá nhiều model, trả về bảng so sánh theo từng k."""
    k_list = TOP_K_LIST if ks is None else ks
    rows = []

    for model in models:
        model.fit(train)
        model_name = getattr(model, "name", model.__class__.__name__)
        for k in k_list:
            res = evaluate_model(model, train, test, k=k)
            rows.append({"model": model_name, **res})

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["k", "ndcg"], ascending=[True, False]).reset_index(drop=True)
    return df


def evaluate_by_user_group(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    bins: list | None = None,
    k: int = TOP_K,
) -> pd.DataFrame:
    """Đánh giá theo nhóm user ít/vừa/nhiều lịch sử (phân tích cold-start)."""
    bin_edges = EVAL_USER_BINS if bins is None else bins
    relevant_map = get_relevant_items(test, threshold=RELEVANT_THRESHOLD)
    eval_users = [u for u, rel in relevant_map.items() if len(rel) > 0]

    if not eval_users:
        return pd.DataFrame(
            columns=["user_group", "n_users", "precision", "recall", "hit_rate", "ndcg", "map"]
        )

    history_counts = train.groupby(COL_USER).size().to_dict()
    user_hist = pd.Series(
        [history_counts.get(u, 0) for u in eval_users],
        index=eval_users,
    )
    groups = pd.cut(user_hist, bins=bin_edges, right=False)

    rows = []
    for group_label, group_series in groups.groupby(groups, observed=False):
        group_users = group_series.index.tolist()
        if not group_users:
            continue
        metrics, _ = _compute_ranking_metrics(model, group_users, relevant_map, k)
        rows.append(
            {
                "user_group": str(group_label),
                "n_users": len(group_users),
                **metrics,
            }
        )

    return pd.DataFrame(rows)
