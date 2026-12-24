"""Bước 8: Đánh giá mô hình khuyến nghị. Người phụ trách: A."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from src.config import (
    COL_ITEM,
    COL_RATING,
    COL_TS,
    COL_USER,
    COLD_START_FRAC,
    COLD_START_NS,
    EVAL_USER_BINS,
    LONG_TAIL_RATIO,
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


def long_tail_items(train: pd.DataFrame, ratio: float = LONG_TAIL_RATIO) -> set:
    """Tập phim đuôi dài: ratio (mặc định 80%) số phim có ít rating nhất trong train."""
    counts = train[COL_ITEM].value_counts()
    return set(counts.index[len(counts) - int(round(ratio * len(counts))):])


def long_tail_share(all_recs: list, tail: set) -> float:
    """Tỉ lệ gợi ý rơi vào nhóm phim đuôi dài."""
    flat = [item for recs in all_recs for item in recs]
    return sum(item in tail for item in flat) / len(flat) if flat else 0.0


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
    recs_out: dict | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    """Đánh giá model đã fit với nhiều k chỉ bằng MỘT lần gọi recommend (k lớn nhất) cho mỗi user.

    Trả về (rows, per_user):
        rows     : mỗi phần tử là dict kết quả cho một k (cùng khóa với evaluate_model).
        per_user : DataFrame (user_id, k, precision, recall, hit_rate, ndcg, map) để kiểm định ghép cặp.
    Đồng thời đo độ trễ gợi ý của từng user (latency_ms_p50, latency_ms_p95).
    users: giới hạn tập user đánh giá (mặc định mọi user có phim "thích" trong test).
    recs_out: nếu truyền một dict thì được điền {user_id: danh sách gợi ý} để dùng lại (vd tính độ phủ giải thích).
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
    if recs_out is not None:
        recs_out.update(recs_by_user)

    tail = long_tail_items(train)
    # Hybrid lọc rồi xếp hạng: số ứng viên phải chấm điểm cho mỗi user
    candidates = getattr(model, "candidate_counts_", None) or {}
    n_candidates = float(np.mean([candidates[u] for u in eval_users if u in candidates])) if candidates else float("nan")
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
            "long_tail_share": long_tail_share(all_recs, tail),
            "n_candidates": n_candidates,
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
    recs_out: dict | None = None,
):
    """Huấn luyện/đánh giá nhiều model, trả về bảng so sánh theo từng k.

    Thêm cột fit_time_sec (thời gian huấn luyện/khai phá). Với return_per_user=True trả thêm
    bảng metric theo từng user (cột model) để chạy paired_wilcoxon.
    recs_out: nếu truyền một dict thì được điền {tên model: {user_id: danh sách gợi ý}}.
    """
    rows, per_user = [], []
    for model in models:
        start = time.perf_counter()
        model.fit(train)
        fit_time = time.perf_counter() - start
        model_name = getattr(model, "name", model.__class__.__name__)
        recs = {}
        res_rows, pu = evaluate_model_multi_k(model, train, test, ks=ks, rating_metrics=rating_metrics, recs_out=recs)
        if recs_out is not None:
            recs_out[model_name] = recs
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

    Trả về mean của mỗi model, hiệu trung bình (a - b), thống kê, p-value và effect_size.
    effect_size: hệ số tương quan hạng (matched-pairs rank-biserial) trong [-1, 1]; dương nghĩa là a tốt hơn b.
    Với hàng nghìn user, khác biệt rất nhỏ cũng có p-value thấp, nên cần xem cả effect_size.
    Nếu hai model cho kết quả giống hệt nhau ở mọi user thì p-value = 1.
    """
    from scipy.stats import rankdata, wilcoxon

    sub = per_user[per_user["k"] == k]
    a = sub[sub["model"] == model_a].set_index(COL_USER)[metric]
    b = sub[sub["model"] == model_b].set_index(COL_USER)[metric]
    a, b = a.align(b, join="inner")
    diff = a - b
    if len(diff) == 0 or np.allclose(diff, 0):
        stat, p, effect = float("nan"), 1.0, 0.0
    else:
        stat, p = wilcoxon(a, b)
        nonzero = diff[diff != 0]
        ranks = rankdata(nonzero.abs())
        effect = float((ranks * np.sign(nonzero)).sum() / ranks.sum())
    return {"model_a": model_a, "model_b": model_b, "metric": f"{metric}@{k}", "n_users": int(len(diff)),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(diff.mean()),
            "statistic": float(stat), "p_value": float(p), "effect_size": effect}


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


def user_group_metrics(per_user: pd.DataFrame, train: pd.DataFrame, bins: list | None = None,
                       k: int = TOP_K) -> pd.DataFrame:
    """Như evaluate_by_user_group nhưng tính từ bảng metric theo từng user, không phải gọi recommend lại.

    per_user: bảng của compare_models(return_per_user=True). Trả về mỗi (model, user_group) một dòng.
    """
    metrics = ["precision", "recall", "hit_rate", "ndcg", "map"]
    sub = per_user[per_user["k"] == k]
    history = sub[COL_USER].map(train.groupby(COL_USER).size()).fillna(0)
    groups = pd.cut(history, bins=EVAL_USER_BINS if bins is None else bins, right=False)
    grouped = sub.assign(user_group=groups).groupby(["model", "user_group"], sort=False, observed=True)
    out = pd.concat([grouped.size().rename("n_users"), grouped[metrics].mean()], axis=1).reset_index()
    out = out.sort_values("user_group", kind="stable").reset_index(drop=True)
    return out.assign(user_group=out["user_group"].astype(str))


def explanation_coverage(recs_by_model: dict, rule_models: dict, k: int = TOP_K) -> pd.DataFrame:
    """Độ phủ giải thích: tỉ lệ gợi ý trong top-k có ít nhất một luật khớp với lịch sử thích của user.

    recs_by_model: {tên model: {user_id: danh sách gợi ý}}; rule_models: {tên bộ luật: model luật đã fit trên cùng train}.
    Trong mỗi bộ luật (cột rule_set), các model so sánh được với nhau, kể cả model không dựa trên luật.
    Bộ luật càng nhiều luật thì độ phủ càng dễ cao, nên đọc kèm n_rules.
    avg_rules và avg_antecedent_len chỉ tính trên các gợi ý giải thích được.
    """
    users = {u for recs in recs_by_model.values() for u in recs}
    rows = []
    for rule_set, rule_model in rule_models.items():
        explained = {u: rule_model.explained_items(rule_model.get_liked_items(u)) for u in users}
        for name, recs in recs_by_model.items():
            n_recs = sum(len(r[:k]) for r in recs.values())
            hits = [explained[u][m] for u, r in recs.items() for m in r[:k] if m in explained[u]]
            rows.append({
                "rule_set": rule_set, "model": name, "k": k,
                "explanation_coverage": len(hits) / n_recs if n_recs else 0.0,
                "avg_rules": float(np.mean([h[0] for h in hits])) if hits else float("nan"),
                "avg_antecedent_len": float(np.mean([h[1] for h in hits])) if hits else float("nan"),
                "n_rules": len(rule_model.rules),
            })
    return pd.DataFrame(rows)


def evaluate_cold_start(models: list, train: pd.DataFrame, test: pd.DataFrame, ns: list | None = None,
                        frac: float = COLD_START_FRAC, seed: int = 0, k: int = TOP_K) -> pd.DataFrame:
    """Mô phỏng người dùng mới: chỉ biết n phim đầu tiên họ thích.

    1. Chọn ngẫu nhiên frac số user làm "user mới" và bỏ hẳn họ khỏi dữ liệu huấn luyện.
    2. Fit từng model trên các user còn lại.
    3. Với mỗi user mới, đưa n phim thích sớm nhất trong train của họ vào recommend_from_items.
    4. Chấm trên các phim họ thích trong test. Các phim khác họ đã rate trong train bị loại khỏi ứng viên,
       nên tập ứng viên giống nhau ở mọi n.
    Chỉ xét user có ít nhất max(ns) phim thích trong train, để mọi n dùng chung một nhóm user.
    Trả về mỗi (model, n) một dòng; user_coverage = tỉ lệ user nhận được ít nhất một gợi ý.
    """
    ns = sorted(COLD_START_NS if ns is None else ns)
    relevant = get_relevant_items(test)
    liked = train[train[COL_RATING] >= RELEVANT_THRESHOLD].sort_values([COL_USER, COL_TS], kind="stable")
    history = liked[liked[COL_USER].isin(relevant)].groupby(COL_USER)[COL_ITEM].apply(list)
    eligible = history[history.map(len) >= ns[-1]].index.to_numpy()
    if not len(eligible):
        return pd.DataFrame()
    size = min(len(eligible), max(1, int(round(frac * train[COL_USER].nunique()))))
    cold = np.sort(np.random.default_rng(seed).choice(eligible, size=size, replace=False))
    is_cold = train[COL_USER].isin(cold)
    warm_train = train[~is_cold]
    seen = train[is_cold].groupby(COL_USER)[COL_ITEM].apply(set).to_dict()

    rows = []
    for model in models:
        model.fit(warm_train)
        for n in ns:
            user_rows, n_served = [], 0
            for u in cold:
                given = history[u][:n]
                recs = model.recommend_from_items(given, k=k + len(seen[u]))
                recs = [m for m in recs if m not in seen[u]][:k]
                n_served += bool(recs)
                user_rows.append(_user_metrics(recs, relevant[u], k))
            rows.append({"model": getattr(model, "name", model.__class__.__name__), "n_items": n, "k": k,
                         "n_users": len(cold), **pd.DataFrame(user_rows).mean().to_dict(),
                         "user_coverage": n_served / len(cold)})
    return pd.DataFrame(rows)
