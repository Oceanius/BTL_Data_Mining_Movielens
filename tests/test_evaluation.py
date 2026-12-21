"""Test cho evaluation.py (pytest). Người phụ trách: A."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    aggregate_runs,
    average_per_user,
    average_precision_at_k,
    compare_models,
    coverage,
    diversity,
    evaluate_by_user_group,
    evaluate_model,
    fallback_rate,
    get_relevant_items,
    hit_rate_at_k,
    mae,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    rmse,
)
from src.recommenders.base import BaseRecommender


class _DummyRecommender(BaseRecommender):
    """Model giả lập dùng cho unit test của evaluation."""

    def __init__(self, with_predict: bool = False):
        super().__init__()
        self.with_predict = with_predict
        self.popular_items: list[int] = []

    def fit(self, train_df: pd.DataFrame) -> "_DummyRecommender":
        self._build_user_seen(train_df)
        self.popular_items = train_df["movie_id"].value_counts().index.tolist()
        return self

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> list:
        seen = self.get_seen(user_id) if exclude_seen else set()
        recs = [m for m in self.popular_items if m not in seen]
        if user_id == 2:
            self.fallback_users_.add(user_id)
        return recs[:k]

    def predict(self, user_id: int, movie_id: int) -> float:
        if not self.with_predict:
            raise NotImplementedError
        return 4.0


def test_precision_at_k_manual():
    """So với kết quả tính tay trên ví dụ nhỏ."""
    recs = [10, 20, 30, 40, 50]
    relevant = {20, 40, 99}
    assert precision_at_k(recs, relevant, k=4) == pytest.approx(2 / 4)
    assert precision_at_k([], relevant, k=5) == 0.0
    assert precision_at_k(recs, relevant, k=0) == 0.0


def test_recall_at_k_manual():
    """So với kết quả tính tay."""
    recs = [10, 20, 30, 40]
    relevant = {20, 40, 99}
    assert recall_at_k(recs, relevant, k=4) == pytest.approx(2 / 3)
    assert recall_at_k(recs, set(), k=4) == 0.0


def test_hit_rate_and_map():
    """Kiểm tra HitRate@k và AP@k trên ví dụ tính tay."""
    recs = [1, 2, 3, 4]
    relevant = {2, 4}
    assert hit_rate_at_k(recs, relevant, k=2) == 1.0
    assert hit_rate_at_k(recs, {9}, k=4) == 0.0
    # Hit tại vị trí 2 (1/2) và vị trí 4 (2/4), chia cho min(2, 4) = 2
    expected_ap = (0.5 + 0.5) / 2
    assert average_precision_at_k(recs, relevant, k=4) == pytest.approx(expected_ap)


def test_ndcg_perfect_ranking():
    """Xếp hạng hoàn hảo cho NDCG = 1."""
    recs = [10, 20, 30, 40]
    relevant = {10, 20}
    assert ndcg_at_k(recs, relevant, k=4) == pytest.approx(1.0)
    assert ndcg_at_k([99, 98], relevant, k=2) == 0.0


def test_rmse_and_mae():
    """Kiểm tra RMSE và MAE."""
    y_true = [3.0, 4.0, 5.0]
    y_pred = [3.0, 2.0, 5.0]
    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(4.0 / 3.0))


def test_coverage_range():
    """Coverage nằm trong [0, 1]."""
    all_recs = [[1, 2], [2, 3]]
    cov = coverage(all_recs, n_items=6)
    assert 0.0 <= cov <= 1.0
    assert cov == pytest.approx(3 / 6)
    assert coverage(all_recs, n_items=0) == 0.0


def test_novelty_and_diversity():
    """Kiểm tra novelty và diversity với DataFrame similarity."""
    all_recs = [[1, 2]]
    pop = {1: 0.5, 2: 0.25}
    expected_nov = (-math.log2(0.5) - math.log2(0.25)) / 2
    assert novelty(all_recs, pop) == pytest.approx(expected_nov)

    sim_df = pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]],
        index=[1, 2],
        columns=[1, 2],
    )
    assert diversity(all_recs, sim_df) == pytest.approx(0.8)


def test_evaluate_compare_and_user_groups():
    """Kiểm tra pipeline evaluate_model, compare_models, evaluate_by_user_group và fallback_rate."""
    train = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2],
            "movie_id": [10, 20, 30, 10],
            "rating": [5.0, 4.0, 3.0, 4.5],
            "timestamp": [1, 2, 3, 4],
        }
    )
    test = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": [40, 20],
            "rating": [4.5, 4.0],
            "timestamp": [5, 6],
        }
    )
    train = pd.concat(
        [train, pd.DataFrame({"user_id": [3], "movie_id": [40], "rating": [5.0], "timestamp": [7]})],
        ignore_index=True,
    )

    rel_map = get_relevant_items(test, threshold=4.0)
    assert rel_map == {1: {40}, 2: {20}}

    rank_only_model = _DummyRecommender(with_predict=False).fit(train)
    assert rank_only_model.get_seen(1) == {10, 20, 30}
    res = evaluate_model(rank_only_model, train, test, k=2)
    assert res["n_eval_users"] == 2
    assert math.isnan(res["rmse"])
    assert fallback_rate(rank_only_model, [1, 2]) == pytest.approx(0.5)

    pred_model = _DummyRecommender(with_predict=True)
    comp = compare_models([pred_model], train, test, ks=[1, 2])
    assert list(comp["k"]) == [1, 2]
    assert not np.isnan(comp["rmse"].iloc[0])

    groups_df = evaluate_by_user_group(pred_model, train, test, bins=[0, 2, 5], k=2)
    assert len(groups_df) == 2


def test_multi_k_matches_single_k_and_stats():
    """Một lần gọi multi-k cho cùng kết quả với evaluate_model từng k; Wilcoxon và Holm hoạt động."""
    from src.evaluation import (compare_models, evaluate_model, evaluate_model_multi_k,
                                holm_correction, paired_wilcoxon)
    from src.recommenders.popularity import PopularityRecommender
    from src.recommenders.random_rec import RandomRecommender
    from src.config import COL_ITEM, COL_RATING, COL_USER

    rng = np.random.default_rng(1)
    rows = [(u, int(m), float(rng.integers(1, 6)), i)
            for i, (u, m) in enumerate((u, m) for u in range(1, 31)
                                       for m in rng.choice(np.arange(1, 41), 12, replace=False))]
    df = pd.DataFrame(rows, columns=[COL_USER, COL_ITEM, COL_RATING, "timestamp"])
    train, test = df[df["timestamp"] % 4 != 0], df[df["timestamp"] % 4 == 0]

    pop = PopularityRecommender(strategy="count").fit(train)
    multi, per_user = evaluate_model_multi_k(pop, train, test, ks=[5, 10], rating_metrics=False)
    single = evaluate_model(pop, train, test, k=5, rating_metrics=False)
    assert multi[0]["ndcg"] == pytest.approx(single["ndcg"])
    assert set(per_user["k"]) == {5, 10}
    assert multi[0]["latency_ms_p95"] >= 0

    pop2 = PopularityRecommender(strategy="count")
    pop2.name = "Pop"
    rnd = RandomRecommender()
    rnd.name = "Rand"
    table, pu = compare_models([pop2, rnd], train, test, ks=[10], rating_metrics=False, return_per_user=True)
    assert set(table["model"]) == {"Pop", "Rand"} and "fit_time_sec" in table
    res = paired_wilcoxon(pu, "Pop", "Rand", "ndcg", 10)
    assert 0.0 <= res["p_value"] <= 1.0
    assert paired_wilcoxon(pu, "Pop", "Pop", "ndcg", 10)["p_value"] == 1.0

    assert holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_aggregate_runs_mean_std_and_order():
    runs = pd.DataFrame({
        "model": ["B", "A", "B", "A"], "k": [10] * 4, "seed": [1, 1, 2, 2], "split": ["random"] * 4,
        "ndcg": [0.2, 0.1, 0.4, 0.3], "precision": [0.1, 0.1, 0.1, 0.1],
    })
    agg = aggregate_runs(runs)
    assert agg["model"].tolist() == ["B", "A"]                       # giữ thứ tự xuất hiện
    b = agg.set_index("model").loc["B"]
    assert b["ndcg"] == pytest.approx(0.3)
    assert b["ndcg_std"] == pytest.approx(np.std([0.2, 0.4], ddof=1))
    assert b["precision_std"] == pytest.approx(0.0)
    assert b["n_seeds"] == 2
    assert "seed_std" not in agg.columns


def test_average_per_user_over_seeds():
    pu = pd.DataFrame({"model": ["A"] * 3, "k": [10] * 3, "user_id": [1, 1, 2], "seed": [1, 2, 1],
                       "ndcg": [0.0, 1.0, 0.5], "precision": [0.0, 0.2, 0.1]})
    avg = average_per_user(pu).set_index("user_id")
    assert avg.loc[1, "ndcg"] == pytest.approx(0.5)
    assert avg.loc[2, "ndcg"] == pytest.approx(0.5)
