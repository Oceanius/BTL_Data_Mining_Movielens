"""Chạy bước 7-8: tune trên validation, huấn luyện mọi model và đánh giá trên test.

Chạy:
    python scripts/run_eval.py                    # đầy đủ
    python scripts/run_eval.py --quick            # chỉ thử giá trị đầu của mỗi lưới, để kiểm tra nhanh
    python scripts/run_eval.py --rating-metrics   # tính thêm RMSE/MAE cho model dự đoán rating (chậm)

Quy trình (không chạm test cho tới bước cuối):
    1. Cắt validation từ train (train_valid_split, cùng cách chia thời gian).
    2. Tune từng model trên (train_sub, valid) theo NDCG@TOP_K, lưới trong config.TUNE_GRID.
    3. Fit lại các model với tham số tốt nhất trên toàn bộ train, đánh giá MỘT lần trên test.
    4. Lưu bảng so sánh, metric theo từng user, kiểm định Wilcoxon + Holm, kết quả theo nhóm user,
       ví dụ gợi ý kèm giải thích, và hình vào reports/.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import config, utils, visualization as V
from src.evaluation import (
    compare_models,
    evaluate_by_user_group,
    evaluate_model_multi_k,
    holm_correction,
    paired_wilcoxon,
)
from src.preprocessing import load_processed, train_valid_split
from src.recommenders.assoc_rule import AssocRuleRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.item_cf import ItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.random_rec import RandomRecommender
from src.recommenders.svd_mf import SVDRecommender
from src.recommenders.user_cf import UserCFRecommender

logger = utils.get_logger("run_eval")

ASSOC_MAX_LEN = 3          # vế trái tối đa 2 phim: đủ cho gợi ý, tránh bùng nổ số itemset trên ml-1m
TUNE_MAX_USERS = 2000      # số user (lấy mẫu cố định) dùng để chấm điểm khi tune, cho nhanh


# -----------------------------------------------------------------------------
# Khởi tạo model
# -----------------------------------------------------------------------------
def _named(model, name: str):
    model.name = name
    return model


def make_assoc(params: dict, with_fallback: bool = True) -> AssocRuleRecommender:
    """AssocRule với tham số đã chọn; fallback = Popularity theo số lượt (chuẩn cho top-N)."""
    return AssocRuleRecommender(
        min_support=params["min_support"], min_conf=params["min_conf"], min_lift=config.MIN_LIFT,
        score_by=params["score_by"], agg=params["agg"], max_len=ASSOC_MAX_LEN, top_n_items=None,
        fallback=PopularityRecommender(strategy="count") if with_fallback else None,
    )


FACTORIES = {
    "item_cf": lambda p: ItemCFRecommender(k_neighbors=p["k_neighbors"], sim=p["sim"]),
    "user_cf": lambda p: UserCFRecommender(k_neighbors=p["k_neighbors"]),
    "svd": lambda p: SVDRecommender(n_factors=p["n_factors"]),
}


def _grid(space: dict, quick: bool) -> list[dict]:
    """Tích Descartes của lưới tham số; quick=True chỉ lấy giá trị đầu của mỗi tham số."""
    keys = list(space)
    values = [space[k][:1] if quick else space[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


# -----------------------------------------------------------------------------
# Tune trên validation
# -----------------------------------------------------------------------------
def _score(model, train_sub, valid, users) -> float:
    rows, _ = evaluate_model_multi_k(model, train_sub, valid, ks=[config.TOP_K],
                                     rating_metrics=False, users=users)
    return rows[0][config.TUNE_METRIC]


def tune_all(train_sub: pd.DataFrame, valid: pd.DataFrame, users: list, quick: bool) -> tuple[dict, pd.DataFrame]:
    """Tune mọi model; trả về ({tên: tham số tốt nhất}, bảng mọi lần thử)."""
    records, best = [], {}

    # Model CF/SVD: mỗi bộ tham số fit một lần
    for name, factory in FACTORIES.items():
        best_score = float("-inf")
        for params in _grid(config.TUNE_GRID[name], quick):
            start = time.perf_counter()
            score = _score(factory(params).fit(train_sub), train_sub, valid, users)
            records.append({"model": name, "params": str(params), "score": score,
                            "seconds": time.perf_counter() - start})
            logger.info("tune %-8s %s -> %s=%.4f", name, params, config.TUNE_METRIC, score)
            if score > best_score:
                best_score, best[name] = score, params

    # Luật: chỉ khai phá lại khi đổi min_support/min_conf; score_by và agg đổi được không cần fit lại
    space = config.TUNE_GRID["assoc"]
    best_score = float("-inf")
    for sup, conf in itertools.product(*( [space[k][:1] if quick else space[k] for k in ("min_support", "min_conf")] )):
        start = time.perf_counter()
        base = {"min_support": sup, "min_conf": conf, "score_by": space["score_by"][0], "agg": space["agg"][0]}
        model = make_assoc(base).fit(train_sub)
        fit_sec = time.perf_counter() - start
        logger.info("tune assoc min_support=%.3f min_conf=%.2f: %d luật (%.1fs)", sup, conf, len(model.rules), fit_sec)
        for score_by, agg in itertools.product(space["score_by"][:1] if quick else space["score_by"],
                                               space["agg"][:1] if quick else space["agg"]):
            model.score_by, model.agg = score_by, agg
            model._w = model._rule_scores()
            params = {**base, "score_by": score_by, "agg": agg}
            score = _score(model, train_sub, valid, users)
            records.append({"model": "assoc", "params": str(params), "score": score, "seconds": fit_sec,
                            "n_rules": len(model.rules)})
            logger.info("tune assoc %s -> %s=%.4f", params, config.TUNE_METRIC, score)
            if score > best_score:
                best_score, best["assoc"] = score, params

    # Hybrid blend (luật + SVD): tune trọng số
    blend = HybridRecommender([make_assoc(best["assoc"], with_fallback=False),
                               FACTORIES["svd"](best["svd"])], mode="blend")
    grid = config.TUNE_GRID["hybrid"]["weights"]
    best["hybrid_blend"] = {"weights": blend.tune_weights(train_sub, valid, grid[:1] if quick else grid)}
    logger.info("tune hybrid_blend -> weights=%s", best["hybrid_blend"]["weights"])
    return best, pd.DataFrame(records)


# -----------------------------------------------------------------------------
# Đánh giá cuối trên test
# -----------------------------------------------------------------------------
def build_models(best: dict | None = None) -> list:
    """Khởi tạo danh sách model (Random, Popularity, AssocRule có/không fallback, ItemCF, UserCF, SVD, Hybrid).

    best: tham số đã tune; None thì dùng giá trị đầu của mỗi lưới trong config.
    """
    if best is None:
        best = {name: _grid(space, quick=True)[0] for name, space in config.TUNE_GRID.items()}
        best["hybrid_blend"] = {"weights": config.TUNE_GRID["hybrid"]["weights"][0]}
    return [
        _named(RandomRecommender(), "Random"),
        _named(PopularityRecommender(strategy="count"), "Popularity"),
        _named(make_assoc(best["assoc"]), "AssocRule"),
        _named(make_assoc(best["assoc"], with_fallback=False), "AssocRule (không fallback)"),
        _named(FACTORIES["item_cf"](best["item_cf"]), "ItemCF"),
        _named(FACTORIES["user_cf"](best["user_cf"]), "UserCF"),
        _named(FACTORIES["svd"](best["svd"]), "SVD"),
        _named(HybridRecommender([make_assoc(best["assoc"], with_fallback=False), FACTORIES["svd"](best["svd"])],
                                 weights=best["hybrid_blend"]["weights"], mode="blend"), "Hybrid (trộn luật+SVD)"),
        _named(HybridRecommender([make_assoc(best["assoc"], with_fallback=False),
                                  FACTORIES["item_cf"](best["item_cf"])], mode="filter"),
               "Hybrid (luật lọc, ItemCF xếp hạng)"),
    ]


def significance(per_user: pd.DataFrame, reference: str = "AssocRule") -> pd.DataFrame:
    """Wilcoxon ghép cặp NDCG@TOP_K giữa reference và mọi model khác, hiệu chỉnh Holm."""
    others = [m for m in per_user["model"].unique() if m != reference]
    tests = [paired_wilcoxon(per_user, reference, m, "ndcg", config.TOP_K) for m in others]
    df = pd.DataFrame(tests)
    if not df.empty:
        df["p_holm"] = holm_correction(df["p_value"].tolist())
    return df


def explanation_examples(model: AssocRuleRecommender, movies: pd.DataFrame, users: list, k: int = 5) -> pd.DataFrame:
    """Ví dụ gợi ý của model luật kèm luật giải thích ("vì bạn đã thích ...")."""
    title = dict(zip(movies[config.COL_ITEM], movies[config.COL_TITLE]))
    rows = []
    for u in users:
        for rank, m in enumerate(model.recommend(u, k=k), start=1):
            rules = model.explain(u, m)
            top = rules[0] if rules else None
            rows.append({
                config.COL_USER: u, "rank": rank, config.COL_ITEM: m, "title": title.get(m, m),
                "because_you_liked": "; ".join(str(title.get(i, i)) for i in top["antecedents"]) if top else "(phổ biến)",
                "confidence": top["confidence"] if top else np.nan,
                "lift": top["lift"] if top else np.nan,
                "n_rules": len(rules),
            })
    return pd.DataFrame(rows)


def main(quick: bool = False, rating_metrics: bool = False) -> None:
    """Tune trên validation, fit lại trên train, compare_models trên test, lưu kết quả và hình."""
    utils.set_seed()
    train, test, movies = load_processed()
    logger.info("Bộ dữ liệu %s: train %d dòng, test %d dòng", config.DATASET, len(train), len(test))

    # (1) validation + mẫu user cố định để tune
    train_sub, valid = train_valid_split(train)
    valid_users = sorted(valid.loc[valid[config.COL_RATING] >= config.RELEVANT_THRESHOLD, config.COL_USER].unique())
    rng = np.random.default_rng(config.SEED)
    tune_users = sorted(rng.choice(valid_users, size=min(TUNE_MAX_USERS, len(valid_users)), replace=False).tolist())

    # (2) tune
    best, tuning = tune_all(train_sub, valid, tune_users, quick)
    utils.save_result(tuning, "tuning_results")
    utils.save_result(pd.DataFrame([{"model": k, "best_params": str(v)} for k, v in best.items()]), "best_params")

    # (3) đánh giá cuối trên test
    models = build_models(best)
    results, per_user = compare_models(models, train, test, ks=config.TOP_K_LIST,
                                       rating_metrics=rating_metrics, return_per_user=True)
    utils.save_result(results, "model_comparison")
    utils.save_result(per_user, "per_user_metrics")
    sig = significance(per_user)
    utils.save_result(sig, "significance_tests")

    groups = pd.concat([evaluate_by_user_group(m, train, test).assign(model=m.name) for m in models],
                       ignore_index=True)
    utils.save_result(groups, "user_group_metrics")

    assoc = next(m for m in models if m.name == "AssocRule")
    sample_users = sorted(test[config.COL_USER].unique())[:5]
    utils.save_result(explanation_examples(assoc, movies, sample_users), "explanation_examples")

    # (4) hình
    utils.save_fig(V.plot_model_comparison(results), "fig_eval_model_comparison")
    utils.save_fig(V.plot_metric_vs_k(results, "ndcg"), "fig_eval_ndcg_vs_k")
    utils.save_fig(V.plot_cold_start(groups, "ndcg"), "fig_eval_user_groups")
    utils.save_fig(V.plot_accuracy_vs_diversity(results, x="coverage", y="ndcg"), "fig_eval_ndcg_vs_coverage")

    view = results[results["k"] == config.TOP_K][["model", "precision", "recall", "ndcg", "coverage",
                                                   "fallback_rate", "rule_user_coverage", "latency_ms_p95"]]
    logger.info("Kết quả tại K=%d:\n%s", config.TOP_K, view.to_string(index=False))
    logger.info("Đã lưu kết quả vào %s và %s", config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune, huấn luyện và đánh giá các recommender.")
    parser.add_argument("--quick", action="store_true", help="chỉ thử giá trị đầu của mỗi lưới tham số")
    parser.add_argument("--rating-metrics", action="store_true", help="tính thêm RMSE/MAE (chậm trên ml-1m)")
    args = parser.parse_args()
    main(quick=args.quick, rating_metrics=args.rating_metrics)
