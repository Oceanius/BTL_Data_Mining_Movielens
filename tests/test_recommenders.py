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
from src.recommenders.assoc_rule import AdaptiveRuleRecommender, AssocRuleRecommender
from src.recommenders.ease import EASERecommender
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
        "popularity": PopularityRecommender(strategy="likes"),
        "item_cf": ItemCFRecommender(k_neighbors=10),
        "user_cf": UserCFRecommender(k_neighbors=10),
        "ease": EASERecommender(reg=10.0),
        "adaptive": AdaptiveRuleRecommender(max_rules=20, min_conf=0.1, min_count=3,
                                            fallback=PopularityRecommender(strategy="likes")),
        "svd": SVDRecommender(n_factors=5),
        "assoc": AssocRuleRecommender(min_support=0.1, min_conf=0.3, min_lift=1.0,
                                      fallback=PopularityRecommender(strategy="likes"),
                                      top_n_items=None),
        "hybrid_blend": HybridRecommender([_assoc(), SVDRecommender(n_factors=5)], weights=[0.5, 0.5]),
        "hybrid_filter": HybridRecommender([_assoc(), ItemCFRecommender(k_neighbors=10)], mode="filter"),
        "hybrid_filter_adaptive": HybridRecommender(
            [AdaptiveRuleRecommender(max_rules=20, min_conf=0.1, min_count=3), EASERecommender(reg=10.0)],
            mode="filter"),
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
                                 fallback=PopularityRecommender(strategy="likes"),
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
                                 fallback=PopularityRecommender(strategy="likes"),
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


# ---------------------------------------------------------------- định nghĩa "thích" thống nhất
def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame([(u, m, float(r), t) for t, (u, m, r) in enumerate(rows)],
                        columns=[COL_USER, COL_ITEM, COL_RATING, COL_TS])


def test_popularity_likes_ignores_low_ratings():
    """Phim 1 có nhiều rating nhưng đều thấp; phim 2 ít rating hơn nhưng được thích."""
    df = _frame([(1, 1, 1), (2, 1, 2), (3, 1, 1), (1, 2, 5), (2, 2, 4)])
    assert PopularityRecommender(strategy="count").fit(df).top_movies(2) == [1, 2]
    assert PopularityRecommender(strategy="likes").fit(df).top_movies(2) == [2, 1]


@pytest.mark.parametrize("cls", [ItemCFRecommender, UserCFRecommender])
def test_implicit_cf_uses_only_liked_items(cls):
    """Rating thấp không vào ma trận, nhưng phim đó vẫn tính là đã xem."""
    df = _frame([(1, 1, 5), (1, 2, 1), (2, 1, 5), (2, 3, 5), (3, 2, 5), (3, 4, 5)])
    model = cls(k_neighbors=3).fit(df)
    scores = model.score_items(1)
    assert scores[3] > 0          # cùng được user 2 thích với phim 1
    assert scores[4] == 0         # chỉ liên quan tới phim 2, mà user 1 không thích phim 2
    assert 2 not in model.recommend(1, k=4)
    with pytest.raises(NotImplementedError):
        model.predict(1, 3)


def test_svd_ranks_on_unclipped_scores():
    """Điểm vượt 5.0 vẫn phân biệt được khi xếp hạng; chỉ predict() mới cắt."""
    df = _frame([(1, m, 5) for m in (1, 2)] + [(2, m, 1) for m in (1, 2, 3)])
    model = SVDRecommender(n_factors=1, use_bias=False).fit(df)
    model.pred_matrix_[0] = [0.0, 0.0, 7.0]
    assert model.predict(1, 3) == 5.0
    assert model.score_items(1)[3] == 7.0


# ---------------------------------------------------------------- chấm điểm ứng viên, EASE
@pytest.mark.parametrize("name", ["item_cf", "user_cf", "svd", "ease"])
def test_score_candidates_matches_score_items(fitted, name):
    full = fitted[name].score_items(3)
    items = [5, 1, 17, 30]
    got = fitted[name].score_candidates(3, items)
    assert list(got) == items
    np.testing.assert_allclose([got[m] for m in items], [full[m] for m in items], rtol=1e-4, atol=1e-5)


def test_hybrid_filter_does_not_score_full_catalog(ratings, monkeypatch):
    hyb = HybridRecommender([_assoc(), ItemCFRecommender(k_neighbors=10)], mode="filter").fit(ratings)
    monkeypatch.setattr(hyb.models[1], "score_items", lambda u: pytest.fail("không được chấm toàn bộ catalog"))
    assert hyb.score_items(2)


def test_ease_matches_ridge_with_zero_diagonal(ratings):
    """Cột j của B phải là nghiệm ridge khi hồi quy phim j theo các phim còn lại."""
    reg = 10.0
    model = EASERecommender(reg=reg).fit(ratings)
    x = (ratings[ratings[COL_RATING] >= 4].assign(v=1.0)
         .pivot_table(index=COL_USER, columns=COL_ITEM, values="v", fill_value=0.0)
         .reindex(columns=model.items_, fill_value=0.0).to_numpy())
    assert np.all(np.diag(model.weights_) == 0)
    others = [i for i in range(x.shape[1]) if i != 4]
    a = x[:, others]
    expected = np.linalg.solve(a.T @ a + reg * np.eye(len(others)), a.T @ x[:, 4])
    np.testing.assert_allclose(model.weights_[others, 4], expected, atol=1e-5)


# ---------------------------------------------------------------- luật
def test_projected_and_mlxtend_give_same_rules(ratings):
    key = lambda m: {(a, c): round(w, 9) for a, c, w in
                     zip(m.rules["antecedents"], m.rules["consequents"], m.rules["confidence"])}
    a, b = (_assoc(algo=algo, max_len=3).fit(ratings) for algo in ("fpgrowth", "fpgrowth_projected"))
    assert key(a) and key(a) == key(b)
    assert a.recommend(2, k=K) == b.recommend(2, k=K)


@pytest.mark.parametrize("agg", ["max", "sum", "mean"])
def test_rule_scores_match_brute_force(ratings, agg):
    model = _assoc(agg=agg).fit(ratings)
    liked, seen = model.get_liked_items(2), model.get_seen(2)
    by_item: dict = {}
    for a, c, conf in zip(model.rules["antecedents"], model.rules["consequents"], model.rules["confidence"]):
        if a <= liked and not c & seen:
            by_item.setdefault(next(iter(c)), []).append(conf)
    fn = {"max": max, "sum": sum, "mean": np.mean}[agg]
    got = model.score_items(2)
    assert set(got) == set(by_item) and got
    for m, v in by_item.items():
        assert got[m] == pytest.approx(fn(v))


def test_adaptive_rules_match_fpgrowth_on_conditional_db(ratings):
    """Luật của mỗi phim đích phải trùng với kết quả FP-Growth trên cơ sở dữ liệu điều kiện, ở ngưỡng đã chọn."""
    from src.mining import run_fpgrowth
    from src.transactions import build_user_transactions, to_onehot

    model = AdaptiveRuleRecommender(max_rules=15, min_conf=0.2, min_lift=1.0, min_count=3).fit(ratings)
    tx = [frozenset(t) for t in build_user_transactions(ratings)]
    n_checked = 0
    for target, grp in model.rules.groupby(model.rules["consequents"].map(lambda c: next(iter(c)))):
        assert len(grp) <= 15
        cond = [sorted(t - {target}) for t in tx if target in t]
        lowest = round(grp["support"].min() * len(tx))
        freq = run_fpgrowth(to_onehot(cond), (lowest - 0.5) / len(cond), max_len=2)
        n_target = len(cond)
        conf = {}
        for sup, items in zip(freq["support"], freq["itemsets"]):
            conf[items] = sup * n_target / sum(items <= t for t in tx)
        need = max(0.2, n_target / len(tx))
        expected = {x for x, c in conf.items() if c >= need - 1e-9
                    and not any(conf.get(frozenset({i}), 0) >= c - 1e-9 for i in x if len(x) > 1)}
        if len(grp) < 15 and (grp["support"] == grp["support"].iloc[0]).all():
            continue                                  # có thể là nhánh hòa support, không so tập đầy đủ
        assert set(grp["antecedents"]) == expected
        n_checked += 1
    assert n_checked > 5


def test_adaptive_covers_more_targets_than_global_support():
    """Hai phim ít phổ biến luôn đi cùng nhau: min_support chung bỏ sót, ngưỡng riêng thì tìm được."""
    rows = [(u, m, 5) for u in range(100) for m in (1, 2)] + [(u, m, 5) for u in range(4) for m in (8, 9)]
    df = _frame(rows)
    fixed = _assoc(min_support=0.1, min_lift=1.2).fit(df)
    adaptive = AdaptiveRuleRecommender(max_rules=10, min_conf=0.5, min_count=3).fit(df)
    assert frozenset({9}) not in set(fixed.rules["consequents"])
    assert frozenset({9}) in set(adaptive.rules["consequents"])


def test_related_items_matches_direct_count(ratings):
    """related_items phải khớp với support, confidence, lift đếm trực tiếp từ tập phim user thích."""
    model = _assoc(min_support=0.05, min_conf=0.1, min_lift=0.0, max_len=3).fit(ratings)
    liked = ratings[ratings[COL_RATING] >= 4].groupby(COL_USER)[COL_ITEM].apply(set)
    has = lambda m: liked.map(lambda s: m in s)
    out = model.related_items(1, k=50, sort_by="lift")
    assert len(out) and out["lift"].is_monotonic_decreasing and 1 not in set(out[COL_ITEM])
    expected = {}
    for m in range(2, 31):
        both = (has(1) & has(m)).mean()
        if both >= 0.05 and both / has(1).mean() >= 0.1:
            expected[m] = both / has(1).mean() / has(m).mean()
    assert dict(zip(out[COL_ITEM], out["lift"])) == pytest.approx(expected)
    assert len(model.related_items(1, k=2)) == 2
    assert model.related_items(999).empty
