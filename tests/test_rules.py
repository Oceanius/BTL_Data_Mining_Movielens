"""Test cho rules.py (pytest). Người phụ trách: D."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src import rules as R

F = frozenset


@pytest.fixture
def freq():
    """Bảng tập phổ biến nhỏ có đáp án tính tay: sup(1)=.5, sup(2)=.4, sup(3)=.3, sup(1,2)=.3, sup(1,3)=.15, sup(2,3)=.12."""
    return pd.DataFrame({
        "support": [0.5, 0.4, 0.3, 0.3, 0.15, 0.12],
        "itemsets": [F({1}), F({2}), F({3}), F({1, 2}), F({1, 3}), F({2, 3})],
    })


@pytest.fixture
def movies():
    titles = ["Star Wars: Episode IV - A New Hope (1977)", "Empire Strikes Back, The (1980)", "Toy Story (1995)",
              "Toy Story 2 (1999)", "Shrek (2001)", "Shrek 2 (2004)", "Fargo (1996)", "Pulp Fiction (1994)",
              "Matrix, The (1999)", "Matrix Reloaded, The (2003)", "Aladdin (1992)"]
    genres = ["Action|Adventure|Sci-Fi", "Action|Adventure|Sci-Fi", "Animation|Children|Comedy",
              "Animation|Children|Comedy", "Animation|Comedy", "Animation|Comedy", "Comedy|Crime|Drama|Thriller",
              "Comedy|Crime|Drama|Thriller", "Action|Sci-Fi|Thriller", "Action|Sci-Fi|Thriller",
              "Adventure|Animation|Children|Comedy|Musical"]
    return pd.DataFrame({config.COL_ITEM: range(1, 12), config.COL_TITLE: titles, config.COL_GENRES: genres})


def _rule(a, c, conf, sA=0.4, sC=0.3):
    return {"antecedents": F(a), "consequents": F(c), "antecedent support": sA, "consequent support": sC,
            "support": conf * sA, "confidence": conf}


def test_lift_formula(freq):
    """lift = confidence / support(consequent)."""
    rules = R.generate_rules(freq, "confidence", 0.0)
    r = rules[(rules.antecedents == F({1})) & (rules.consequents == F({2}))].iloc[0]
    assert r["confidence"] == pytest.approx(0.3 / 0.5)                  # P(2|1) = 0.6
    assert r["lift"] == pytest.approx(0.6 / 0.4)                        # 1.5
    assert np.allclose(rules["lift"], rules["confidence"] / rules["consequent support"])
    assert r["leverage"] == pytest.approx(0.3 - 0.5 * 0.4)             # 0.1
    assert r["conviction"] == pytest.approx((1 - 0.4) / (1 - 0.6))     # 1.5


def test_generate_rules_threshold_and_empty(freq):
    rules = R.generate_rules(freq, "confidence", 0.6)
    assert (rules["confidence"] >= 0.6).all() and len(rules) > 0
    only_single = freq[freq["itemsets"].map(len) == 1]
    assert R.generate_rules(only_single).empty                          # không có tập >=2 phần tử


def test_add_metrics_idempotent_and_lengths(freq):
    r1 = R.add_metrics(R.generate_rules(freq, "confidence", 0.0))
    r2 = R.add_metrics(r1)
    pd.testing.assert_frame_equal(r1, r2)
    assert set(r1["antecedent_len"]) == {1} and set(r1["consequent_len"]) == {1}


def test_filter_rules_thresholds(freq):
    """Luật sau lọc thỏa mọi ngưỡng."""
    rules = R.generate_rules(freq, "confidence", 0.0)
    out = R.filter_rules(rules, min_conf=0.5, min_lift=1.2, max_antecedent_len=1, single_consequent=True)
    assert len(out) > 0
    assert (out["confidence"] >= 0.5).all() and (out["lift"] >= 1.2).all()
    assert (out["antecedent_len"] <= 1).all() and (out["consequent_len"] == 1).all()


def test_remove_redundant_rules():
    """Luật dư thừa bị loại, luật cần thiết được giữ."""
    rules = pd.DataFrame([
        _rule({1}, {3}, 0.60),          # đơn giản, giữ
        _rule({1, 2}, {3}, 0.60),       # dài hơn, confidence không tăng -> DƯ THỪA
        _rule({1, 4}, {3}, 0.80),       # dài hơn nhưng confidence tăng -> GIỮ
        _rule({5}, {6}, 0.50),          # consequent khác -> GIỮ
    ])
    out = R.remove_redundant_rules(rules)
    kept = {(a, c) for a, c in zip(out.antecedents, out.consequents)}
    assert (F({1}), F({3})) in kept and (F({1, 4}), F({3})) in kept and (F({5}), F({6})) in kept
    assert (F({1, 2}), F({3})) not in kept


def test_top_rules(freq):
    rules = R.generate_rules(freq, "confidence", 0.0)
    top = R.top_rules(rules, "lift", 2)
    assert len(top) == 2 and top["lift"].is_monotonic_decreasing and top["lift"].iloc[0] == rules["lift"].max()


def test_rules_to_readable(freq, movies):
    rules = R.generate_rules(freq, "confidence", 0.0)
    rules = rules[(rules.antecedents == F({3})) & (rules.consequents == F({1}))]   # Toy Story -> Star Wars
    out = R.rules_to_readable(rules, movies)
    assert out["rule"].iloc[0] == "{Toy Story} -> {Star Wars: Episode IV - A New Hope}"
    assert R._short_title("Matrix, The (1999)") == "The Matrix"


def test_group_rules_by_franchise(movies):
    rules = pd.DataFrame([_rule({1}, {2}, .7), _rule({3}, {4}, .7), _rule({5}, {6}, .7),
                          _rule({9}, {10}, .7), _rule({7}, {8}, .7), _rule({3}, {7}, .7)])
    out = R.group_rules_by_franchise(rules, movies)
    assert out["same_franchise"].tolist() == [True, True, True, True, False, False]
    assert out["franchise"].iloc[0] == "Star Wars" and out["franchise"].iloc[3] == "The Matrix"


def test_find_surprising_rules(movies):
    rules = pd.DataFrame([
        {**_rule({7}, {3}, .8), "lift": 5.0, "support": 0.10},    # Fargo -> Toy Story: khác thể loại, khác franchise
        {**_rule({1}, {2}, .8), "lift": 9.0, "support": 0.10},    # Star Wars: cùng franchise -> loại
        {**_rule({3}, {11}, .8), "lift": 6.0, "support": 0.10},   # Toy Story -> Aladdin: cùng thể loại -> loại
        {**_rule({7}, {1}, .8), "lift": 5.5, "support": 0.01},    # support quá nhỏ -> loại
        {**_rule({7}, {5}, .8), "lift": 1.1, "support": 0.10},    # lift thấp -> loại
    ])
    out = R.find_surprising_rules(rules, movies, n=10, min_support=0.05, min_lift=1.5)
    assert [(set(a), set(c)) for a, c in zip(out.antecedents, out.consequents)] == [({7}, {3})]


def test_rule_summary_stats(freq):
    s = R.rule_summary_stats(R.generate_rules(freq, "confidence", 0.0))
    assert {"support", "confidence", "lift"} <= set(s.index) and s.loc["lift", "count"] > 0


def test_sensitivity_analysis_monotonic(freq):
    tab = R.sensitivity_analysis(freq, [0.2, 0.5, 0.8], [1.0, 1.3, 2.0])
    assert tab.shape == (3, 3)
    assert (tab.diff(axis=0).dropna() <= 0).all().all()      # tăng min_conf -> số luật không tăng
    assert (tab.diff(axis=1).dropna(axis=1) <= 0).all().all()  # tăng min_lift -> số luật không tăng


def test_rules_for_items(freq):
    rules = R.generate_rules(freq, "confidence", 0.0)
    out = R.rules_for_items(rules, {1})
    assert len(out) > 0 and all(a <= F({1}) for a in out["antecedents"])
    assert R.rules_for_items(rules, set()).empty


def test_matches_mlxtend_on_real_transactions():
    """Đối chiếu số luật và lift với mlxtend trên giao dịch ngẫu nhiên (xác nhận cài đặt dự phòng đúng)."""
    from mlxtend.frequent_patterns import association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder
    rng = np.random.default_rng(0)
    tx = [list(rng.choice(8, rng.integers(2, 6), replace=False)) for _ in range(200)]
    te = TransactionEncoder()
    oh = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
    fq = fpgrowth(oh, 0.1, use_colnames=True)
    mine = R.generate_rules(fq, "confidence", 0.3)
    scratch = R._scratch_rules(fq, "confidence", 0.3)
    assert len(mine) == len(scratch) > 0
    key = lambda d: d.assign(k=d.antecedents.map(sorted).astype(str) + d.consequents.map(sorted).astype(str)).set_index("k").sort_index()
    assert np.allclose(key(mine)["lift"], key(scratch)["lift"])