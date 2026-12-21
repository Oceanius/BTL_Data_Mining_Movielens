"""Bước 8: Đánh giá mô hình khuyến nghị. Người phụ trách: A."""
from __future__ import annotations

import math
import time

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


def _user_metrics(recs: list, rel: set, k: int) -> dict:
    """Mọi ranking metric @k cho một user."""
    return {
        "precision": precision_at_k(recs, rel, k),
        "recall": recall_at_k(recs, rel, k),
        "hit_rate": hit_rate_at_k(recs, rel, k),
        "ndcg": ndcg_at_k(recs, rel, k),
        "map": average_precision_at_k(recs, rel, k),
    }


def _compute_ranking_metrics(
    model: BaseRecommender,
    eval_users: list,
    relevant_map: dict,
    k: int,
) -> tuple[dict, list]:
    """Tính trung bình các ranking metric và trả về (metrics_dict, all_recs)."""
    rows, all_recs = [], []
    for user_id in eval_users:
        recs = model.recommend(user_id, k=k, exclude_seen=True)
        all_recs.append(recs)
        rows.append(_user_metrics(recs, relevant_map[user_id], k))
    keys = ["precision", "recall", "hit_rate", "ndcg", "map"]
    metrics = {key: float(np.mean([r[key] for r in rows])) if rows else 0.0 for key in keys}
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


def _fallback_stats(model: BaseRecommender, users: list, k: int) -> dict:
    """fallback_rate @k và (với model luật) rule_user_coverage = tỉ lệ user nhận >= 1 gợi ý từ luật.

    AssocRuleRecommender ghi số gợi ý đến từ luật của từng user (rule_rec_counts_), nên tính được
    fallback đúng cho từng k từ một lần gọi recommend với k lớn nhất.
    """
    counts = getattr(model, "rule_rec_counts_", None)
    if counts is not None and users:
        n = [counts.get(u, 0) for u in users]
        has_fallback = getattr(model, "fallback", None) is not None
        return {
            "fallback_rate": float(np.mean([c < k for c in n])) if has_fallback else 0.0,
            "rule_user_coverage": float(np.mean([c > 0 for c in n])),
        }
    return {"fallback_rate": fallback_rate(model, users), "rule_user_coverage": float("nan")}


def evaluate_model_multi_k(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks: list | None = None,
    rating_metrics: bool = True,
    users: list | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    """Đánh giá model đã fit với nhiều k chỉ bằng MỘT lần gọi recommend (k lớn nhất) cho mỗi user.

    Trả về (rows, per_user):
        rows     : mỗi phần tử là dict kết quả cho một k (cùng khóa với evaluate_model).
        per_user : DataFrame (user_id, k, precision, recall, hit_rate, ndcg, map) để kiểm định ghép cặp.
    Đồng thời đo độ trễ gợi ý của từng user (latency_ms_p50, latency_ms_p95).
    users: giới hạn tập user đánh giá (mặc định mọi user có phim "thích" trong test).
    """
    k_list = sorted(TOP_K_LIST if ks is None else ks)
    k_max = k_list[-1]
    relevant_map = get_relevant_items(test, threshold=RELEVANT_THRESHOLD)
    eval_users = [u for u, rel in relevant_map.items() if len(rel) > 0]
    if users is not None:
        allowed = set(users)
        eval_users = [u for u in eval_users if u in allowed]

    recs_by_user, latencies = {}, []
    for user_id in eval_users:
        start = time.perf_counter()
        recs_by_user[user_id] = model.recommend(user_id, k=k_max, exclude_seen=True)
        latencies.append((time.perf_counter() - start) * 1000)

    n_items = int(train[COL_ITEM].nunique())
    item_pop = (train[COL_ITEM].value_counts() / len(train)).to_dict() if len(train) > 0 else {}
    rmse_val, mae_val = (_evaluate_rating_predictions(model, test) if rating_metrics
                         else (float("nan"), float("nan")))
    lat = {
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else float("nan"),
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else float("nan"),
    }

    rows, per_user_rows = [], []
    for k in k_list:
        user_rows = []
        for user_id in eval_users:
            m = _user_metrics(recs_by_user[user_id], relevant_map[user_id], k)
            user_rows.append(m)
            per_user_rows.append({COL_USER: user_id, "k": k, **m})
        keys = ["precision", "recall", "hit_rate", "ndcg", "map"]
        all_recs = [recs_by_user[u][:k] for u in eval_users]
        rows.append({
            "k": k,
            "n_eval_users": len(eval_users),
            **{key: float(np.mean([r[key] for r in user_rows])) if user_rows else 0.0 for key in keys},
            "coverage": coverage(all_recs, n_items),
            "novelty": novelty(all_recs, item_pop),
            **_fallback_stats(model, eval_users, k),
            **lat,
            "rmse": rmse_val,
            "mae": mae_val,
        })
    return rows, pd.DataFrame(per_user_rows)


def evaluate_model(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = TOP_K,
    rating_metrics: bool = True,
) -> dict:
    """Chạy mọi metric cho một model (đã fit) tại một k, trả về dict kết quả."""
    rows, _ = evaluate_model_multi_k(model, train, test, ks=[k], rating_metrics=rating_metrics)
    return rows[0]


def compare_models(
    models: list,
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks: list | None = None,
    rating_metrics: bool = True,
    return_per_user: bool = False,
):
    """Huấn luyện/đánh giá nhiều model, trả về bảng so sánh theo từng k.

    Thêm cột fit_time_sec (thời gian huấn luyện/khai phá). Với return_per_user=True trả thêm
    bảng metric theo từng user (cột model) để chạy paired_wilcoxon.
    """
    rows, per_user = [], []
    for model in models:
        start = time.perf_counter()
        model.fit(train)
        fit_time = time.perf_counter() - start
        model_name = getattr(model, "name", model.__class__.__name__)
        res_rows, pu = evaluate_model_multi_k(model, train, test, ks=ks, rating_metrics=rating_metrics)
        rows.extend({"model": model_name, "fit_time_sec": fit_time, **r} for r in res_rows)
        per_user.append(pu.assign(model=model_name))

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["k", "ndcg"], ascending=[True, False]).reset_index(drop=True)
    if return_per_user:
        return df, (pd.concat(per_user, ignore_index=True) if per_user else pd.DataFrame())
    return df


def paired_wilcoxon(per_user: pd.DataFrame, model_a: str, model_b: str,
                    metric: str = "ndcg", k: int = TOP_K) -> dict:
    """Kiểm định Wilcoxon signed-rank (ghép cặp theo user) giữa hai model trên một metric @k.

    Trả về mean của mỗi model, hiệu trung bình (a - b), thống kê và p-value.
    Nếu hai model cho kết quả giống hệt nhau ở mọi user thì p-value = 1.
    """
    from scipy.stats import wilcoxon

    sub = per_user[per_user["k"] == k]
    a = sub[sub["model"] == model_a].set_index(COL_USER)[metric]
    b = sub[sub["model"] == model_b].set_index(COL_USER)[metric]
    a, b = a.align(b, join="inner")
    diff = a - b
    if len(diff) == 0 or np.allclose(diff, 0):
        stat, p = float("nan"), 1.0
    else:
        stat, p = wilcoxon(a, b)
    return {"model_a": model_a, "model_b": model_b, "metric": f"{metric}@{k}", "n_users": int(len(diff)),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(diff.mean()),
            "statistic": float(stat), "p_value": float(p)}


def aggregate_runs(runs: pd.DataFrame, by: list | None = None) -> pd.DataFrame:
    """Gộp kết quả nhiều lượt chạy (nhiều seed) thành mean ± std.

    runs: bảng có cột seed và các cột trong by (mặc định ["model", "k"]).
    Trả về: cột by, mỗi metric số giữ nguyên tên (= trung bình), thêm <metric>_std và n_seeds.
    Thứ tự dòng giữ theo lần xuất hiện đầu tiên trong runs.
    """
    by = ["model", "k"] if by is None else list(by)
    skip = set(by) | {"seed", "split"}
    metrics = [c for c in runs.columns if c not in skip and pd.api.types.is_numeric_dtype(runs[c])]
    grouped = runs.groupby(by, sort=False)
    mean = grouped[metrics].mean()
    std = grouped[metrics].std(ddof=1).add_suffix("_std")
    n = grouped["seed"].nunique().rename("n_seeds") if "seed" in runs.columns else grouped.size().rename("n_seeds")
    return pd.concat([mean, std, n], axis=1).reset_index()


def average_per_user(per_user: pd.DataFrame) -> pd.DataFrame:
    """Trung bình metric của mỗi (model, k, user) qua các seed, để kiểm định ghép cặp một lần cho cả 5 seed."""
    metrics = [c for c in ("precision", "recall", "hit_rate", "ndcg", "map") if c in per_user.columns]
    return per_user.groupby(["model", "k", COL_USER], sort=False)[metrics].mean().reset_index()


def holm_correction(p_values: list) -> list:
    """Hiệu chỉnh Holm cho nhiều kiểm định; trả về p-value đã hiệu chỉnh theo đúng thứ tự đầu vào."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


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
