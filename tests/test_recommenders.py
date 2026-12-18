"""Test chung cho mọi recommender (pytest). Người phụ trách: E.

Dữ liệu giả dùng đúng tên cột chuẩn trong config (user_id, movie_id, rating, timestamp),
nên test sẽ bắt lỗi nếu model dùng sai tên cột hoặc thiếu import.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import COL_ITEM, COL_RATING, COL_TS, COL_USER
from src.evaluation import evaluate_model
from src.recommenders.assoc_rule import AssocRuleRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.item_cf import ItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.random_rec import RandomRecommender
from src.recommenders.svd_mf import SVDRecommender
from src.recommenders.user_cf import UserCFRecommender

K = 5


@pytest.fixture(scope="module")
def ratings() -> pd.DataFrame:
    """40 user × 30 phim, mỗi user rate ngẫu nhiên 15 phim (cố định seed)."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 41):
        for m in rng.choice(np.arange(1, 31), size=15, replace=False):
            rows.append((u, int(m), float(rng.integers(1, 6)), len(rows)))
    return pd.DataFrame(rows, columns=[COL_USER, COL_ITEM, COL_RATING, COL_TS])


def _all_models():
    return {
        "random": RandomRecommender(),
        "popularity": PopularityRecommender(strategy="count"),
        "item_cf": ItemCFRecommender(k_neighbors=10),
        "user_cf": UserCFRecommender(k_neighbors=10),
        "svd": SVDRecommender(n_factors=5),
        "assoc": AssocRuleRecommender(min_support=0.1, min_conf=0.3, min_lift=1.0,
                                      fallback=PopularityRecommender(strategy="count"),
                                      top_n_items=None),
        "hybrid_blend": HybridRecommender([_assoc(), SVDRecommender(n_factors=5)], weights=[0.5, 0.5]),
        "hybrid_filter": HybridRecommender([_assoc(), ItemCFRecommender(k_neighbors=10)], mode="filter"),
    }


def _assoc(**kw):
    params = dict(min_support=0.1, min_conf=0.3, min_lift=1.0, top_n_items=None)
    params.update(kw)
    return AssocRuleRecommender(**params)


@pytest.fixture(scope="module")
def fitted(ratings):
    return {name: m.fit(ratings) for name, m in _all_models().items()}


@pytest.mark.parametrize("name", list(_all_models()))
def test_recommend_returns_k_items(fitted, name):
    """Mọi model trả đúng k phim, không trùng lặp."""
    recs = fitted[name].recommend(1, k=K)
    assert len(recs) == K
    assert len(set(recs)) == K


@pytest.mark.parametrize("name", list(_all_models()))
def test_no_seen_items(fitted, ratings, name):
    """Gợi ý không chứa phim user đã xem khi exclude_seen=True."""
    seen = set(ratings.loc[ratings[COL_USER] == 1, COL_ITEM])
    assert not set(fitted[name].recommend(1, k=K, exclude_seen=True)) & seen


def test_assoc_fallback_when_no_rule(ratings):
    """User không khớp luật nào vẫn nhận gợi ý từ fallback, và được ghi nhận để tính fallback_rate."""
    # min_conf = 1.01: không luật nào qua được ngưỡng -> mọi user phải dùng fallback
    model = AssocRuleRecommender(min_support=0.1, min_conf=1.01, min_lift=1.0,
                                 fallback=PopularityRecommender(strategy="count"),
                                 top_n_items=None).fit(ratings)
    recs = model.recommend(1, k=K)
    assert len(recs) == K
    assert model.used_fallback(1)
    assert 1 in model.no_rule_users_


def test_evaluate_model_runs_for_assoc(ratings):
    """evaluate_model chạy được với AssocRuleRecommender (trước đây lỗi thiếu fallback_users_)."""
    train = ratings[ratings[COL_TS] % 5 != 0]
    test = ratings[ratings[COL_TS] % 5 == 0]
    model = AssocRuleRecommender(min_support=0.1, min_conf=0.3, min_lift=1.0,
                                 fallback=PopularityRecommender(strategy="count"),
                                 top_n_items=None).fit(train)
    res = evaluate_model(model, train, test, k=K)
    assert 0.0 <= res["fallback_rate"] <= 1.0
    assert res["n_eval_users"] > 0


@pytest.mark.parametrize("name", ["random", "popularity", "assoc"])
def test_unknown_user(fitted, name):
    """User chưa từng thấy không làm model lỗi và vẫn nhận top phổ biến."""
    recs = fitted[name].recommend(99999, k=K)
    assert len(recs) == K


@pytest.mark.parametrize("name", ["item_cf", "user_cf", "svd"])
def test_unknown_user_cf_no_crash(fitted, name):
    """Các model CF không có thông tin về user mới: trả danh sách rỗng, không lỗi."""
    assert fitted[name].recommend(99999, k=K) == []


def test_hybrid_normalize_scores():
    norm = HybridRecommender.normalize_scores({1: 2.0, 2: 4.0, 3: 3.0})
    assert norm == {1: 0.0, 2: 1.0, 3: 0.5}
    assert HybridRecommender.normalize_scores({1: 5.0, 2: 5.0}) == {1: 1.0, 2: 1.0}


def test_hybrid_blend_weight_one_equals_component(ratings):
    """Trọng số [0, 1] thì thứ hạng của hybrid trùng với model thứ hai."""
    svd = SVDRecommender(n_factors=5).fit(ratings)
    hyb = HybridRecommender([_assoc(), SVDRecommender(n_factors=5)], weights=[0.0, 1.0]).fit(ratings)
    assert hyb.recommend(3, k=K) == svd.recommend(3, k=K)


def test_hybrid_filter_only_rule_candidates_then_fill(ratings):
    """mode=filter: phim xếp đầu phải là ứng viên do luật đề xuất; thiếu thì bổ sung đủ k."""
    hyb = HybridRecommender([_assoc(), ItemCFRecommender(k_neighbors=10)], mode="filter").fit(ratings)
    candidates = set(hyb.models[0].score_items(2))
    recs = hyb.recommend(2, k=K)
    n_from_rules = hyb.rule_rec_counts_[2]
    assert len(recs) == K
    assert set(recs[:n_from_rules]) <= candidates


def test_hybrid_tune_weights_picks_from_grid(ratings):
    train = ratings[ratings[COL_TS] % 5 != 0]
    valid = ratings[ratings[COL_TS] % 5 == 0]
    hyb = HybridRecommender([_assoc(), SVDRecommender(n_factors=5)])
    grid = [[0.2, 0.8], [0.8, 0.2]]
    assert hyb.tune_weights(train, valid, grid) in grid
