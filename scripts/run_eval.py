"""Chạy bước 7-8: tune trên validation, huấn luyện mọi model và đánh giá trên test, theo giao thức nhiều seed.

Chạy:
    python scripts/run_eval.py                    # đầy đủ: 5 seed chia ngẫu nhiên + 1 lượt chia thời gian
    python scripts/run_eval.py --quick            # chỉ thử giá trị đầu của mỗi lưới, để kiểm tra nhanh
    python scripts/run_eval.py --seeds 42 43      # chỉ chạy một số seed (vd khi chia việc giữa các phiên Kaggle)
    python scripts/run_eval.py --no-temporal      # bỏ lượt chia thời gian
    python scripts/run_eval.py --tune-per-seed    # tune lại cho từng lượt chạy (chặt hơn, chậm gấp đôi)
    python scripts/run_eval.py --no-cold-start    # bỏ phần mô phỏng người dùng mới
    python scripts/run_eval.py --fresh            # bỏ qua kết quả từng lượt đã lưu, chạy lại từ đầu
    python scripts/run_eval.py --rating-metrics   # tính thêm RMSE/MAE cho model dự đoán rating (chậm)

Giao thức (PLAN.md mục 4, không chạm test cho tới bước cuối):
    1. Lấy toàn bộ rating đã làm sạch (train + test do run_preprocess lưu).
    2. Chia chính: với mỗi seed trong config.SEEDS, holdout ngẫu nhiên 20% rating của mỗi user làm test.
       Kiểm tra độ vững: thêm một lượt chia theo thời gian (20% rating mới nhất của mỗi user).
    3. Tune MỘT lần trên validation cắt (ngẫu nhiên) từ train của seed config.SEEDS[0], theo NDCG@TOP_K,
       rồi dùng chung tham số tốt nhất cho mọi lượt. --tune-per-seed: tune riêng cho từng lượt.
    4. Mỗi lượt: fit lại trên toàn bộ train của lượt đó, đánh giá MỘT lần trên test.
       Mỗi lượt chia ngẫu nhiên còn đo độ phủ giải thích và mô phỏng người dùng mới (chỉ biết 1, 3, 5, 10 phim).
    5. Gộp mean ± std qua các seed, kiểm định Wilcoxon (trên metric trung bình qua seed của từng user) + Holm,
       lưu bảng và hình vào reports/.

Kết quả từng lượt được lưu ngay vào reports/results/runs/<bộ dữ liệu>/, nên phiên Kaggle bị ngắt
thì chạy lại lệnh cũ sẽ bỏ qua các lượt đã xong.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import config, utils, visualization as V
from src.evaluation import (
    aggregate_runs,
    average_per_user,
    compare_models,
    evaluate_cold_start,
    evaluate_model_multi_k,
    explanation_coverage,
    holm_correction,
    paired_wilcoxon,
    user_group_metrics,
)
from src.preprocessing import load_all_ratings, load_processed, make_split, train_valid_split
from src.recommenders.assoc_rule import AdaptiveRuleRecommender, AssocRuleRecommender
from src.recommenders.ease import EASERecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.item_cf import ItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.random_rec import RandomRecommender
from src.recommenders.svd_mf import SVDRecommender
from src.recommenders.user_cf import UserCFRecommender

logger = utils.get_logger("run_eval")

ASSOC_MAX_LEN = 3          # vế trái tối đa 2 phim: đủ cho gợi ý, tránh bùng nổ số itemset trên ml-1m
RULE_ALGO = "fpgrowth_projected"   # cùng tập luật với "fpgrowth" của mlxtend, nhanh hơn nhiều trên giao dịch dài
TUNE_MAX_USERS = 2000      # số user (lấy mẫu cố định) dùng để chấm điểm khi tune, cho nhanh
RUNS_VERSION = "v3"        # đổi khi thêm/sửa model, để không dùng lẫn kết quả từng lượt đã lưu của bản cũ


# -----------------------------------------------------------------------------
# Khởi tạo model
# -----------------------------------------------------------------------------
def _named(model, name: str):
    model.name = name
    return model


def _fallback(with_fallback: bool):
    """Popularity theo số lượt thích, dùng khi luật không đủ gợi ý."""
    return PopularityRecommender(strategy="likes") if with_fallback else None


def make_assoc(params: dict, with_fallback: bool = True, max_len: int = ASSOC_MAX_LEN) -> AssocRuleRecommender:
    """Luật với một min_support chung cho mọi phim."""
    return AssocRuleRecommender(
        min_support=params["min_support"], min_conf=params["min_conf"], min_lift=config.MIN_LIFT, algo=RULE_ALGO,
        score_by=params["score_by"], agg=params["agg"], max_len=max_len, top_n_items=None,
        fallback=_fallback(with_fallback),
    )


def make_pair_rules(params: dict) -> AssocRuleRecommender:
    """Chỉ dùng luật cặp A -> B (theo Osadchiy và cộng sự, 2019)."""
    return make_assoc(params, max_len=2)


def make_adaptive(params: dict, with_fallback: bool = True) -> AdaptiveRuleRecommender:
    """Luật với min_support riêng cho từng phim đích (theo Lin và cộng sự, 2002)."""
    return AdaptiveRuleRecommender(
        max_rules=params["max_rules"], min_conf=params["min_conf"], max_len=ASSOC_MAX_LEN,
        score_by=params["score_by"], agg=params["agg"], fallback=_fallback(with_fallback),
    )


# Các model luật: score_by và agg đổi được mà không cần khai phá lại
RULE_FACTORIES = {"assoc": make_assoc, "pair_rules": make_pair_rules, "adaptive": make_adaptive}

FACTORIES = {
    "item_cf": lambda p: ItemCFRecommender(k_neighbors=p["k_neighbors"], sim=p["sim"]),
    "user_cf": lambda p: UserCFRecommender(k_neighbors=p["k_neighbors"]),
    "svd": lambda p: SVDRecommender(n_factors=p["n_factors"], use_bias=p["use_bias"]),
    "ease": lambda p: EASERecommender(reg=p["reg"]),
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

    # Model luật: chỉ khai phá lại khi đổi tham số khai phá; score_by và agg đổi được không cần fit lại
    for name, factory in RULE_FACTORIES.items():
        space = config.TUNE_GRID[name]
        best_score = float("-inf")
        for mining in _grid({k: v for k, v in space.items() if k not in ("score_by", "agg")}, quick):
            start = time.perf_counter()
            model = factory({**mining, "score_by": space["score_by"][0], "agg": space["agg"][0]}).fit(train_sub)
            fit_sec = time.perf_counter() - start
            logger.info("tune %s %s: %d luật (%.1fs)", name, mining, len(model.rules), fit_sec)
            for scoring in _grid({k: space[k] for k in ("score_by", "agg")}, quick):
                model.score_by, model.agg = scoring["score_by"], scoring["agg"]
                model._w = model._rule_scores()
                params = {**mining, **scoring}
                score = _score(model, train_sub, valid, users)
                records.append({"model": name, "params": str(params), "score": score, "seconds": fit_sec,
                                "n_rules": len(model.rules)})
                logger.info("tune %s %s -> %s=%.4f", name, params, config.TUNE_METRIC, score)
                if score > best_score:
                    best_score, best[name] = score, params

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
def build_models(best: dict | None = None, seed: int = config.SEED) -> list:
    """Khởi tạo danh sách model: Random, Popularity, các model luật, ItemCF, UserCF, SVD, EASE, Hybrid.

    best: tham số đã tune; None thì dùng giá trị đầu của mỗi lưới trong config.
    """
    if best is None:
        best = {name: _grid(space, quick=True)[0] for name, space in config.TUNE_GRID.items()}
        best["hybrid_blend"] = {"weights": config.TUNE_GRID["hybrid"]["weights"][0]}
    return [
        _named(RandomRecommender(seed=seed), "Random"),
        _named(PopularityRecommender(strategy="likes"), "Popularity"),
        _named(make_assoc(best["assoc"]), "AssocRule"),
        _named(make_assoc(best["assoc"], with_fallback=False), "AssocRule (không fallback)"),
        _named(make_pair_rules(best["pair_rules"]), "PairRule"),
        _named(make_adaptive(best["adaptive"]), "AdaptiveRule"),
        _named(FACTORIES["item_cf"](best["item_cf"]), "ItemCF"),
        _named(FACTORIES["user_cf"](best["user_cf"]), "UserCF"),
        _named(FACTORIES["svd"](best["svd"]), "SVD"),
        _named(FACTORIES["ease"](best["ease"]), "EASE"),
        _named(HybridRecommender([make_assoc(best["assoc"], with_fallback=False), FACTORIES["svd"](best["svd"])],
                                 weights=best["hybrid_blend"]["weights"], mode="blend"), "Hybrid (trộn luật+SVD)"),
        _named(HybridRecommender([make_assoc(best["assoc"], with_fallback=False),
                                  FACTORIES["item_cf"](best["item_cf"])], mode="filter"),
               "Hybrid (luật lọc, ItemCF xếp hạng)"),
        _named(HybridRecommender([make_assoc(best["assoc"], with_fallback=False),
                                  FACTORIES["ease"](best["ease"])], mode="filter"),
               "Hybrid (luật lọc, EASE xếp hạng)"),
        _named(HybridRecommender([make_adaptive(best["adaptive"], with_fallback=False),
                                  FACTORIES["ease"](best["ease"])], mode="filter"),
               "Hybrid (luật adaptive lọc, EASE xếp hạng)"),
    ]


def build_cold_start_models(best: dict) -> list:
    """Các model gợi ý được cho người dùng chưa có trong dữ liệu huấn luyện (chỉ cần danh sách phim đã thích).

    Không có UserCF và SVD: hai model này cần dòng của user trong ma trận lúc huấn luyện.
    """
    names = {"Popularity", "AssocRule", "AssocRule (không fallback)", "PairRule", "AdaptiveRule", "ItemCF", "EASE"}
    return [m for m in build_models(best) if m.name in names]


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


def run_tag(split: str, seed: int) -> str:
    return f"{split}_s{seed}" if split == "random" else split


def tune_on(train: pd.DataFrame, split: str, seed: int, quick: bool) -> tuple[dict, pd.DataFrame]:
    """Cắt validation từ train (cùng kiểu chia với test), lấy mẫu user cố định rồi tune mọi model."""
    train_sub, valid = train_valid_split(train, split=split, seed=seed)
    valid_users = sorted(valid.loc[valid[config.COL_RATING] >= config.RELEVANT_THRESHOLD, config.COL_USER].unique())
    rng = np.random.default_rng(seed)
    tune_users = sorted(rng.choice(valid_users, size=min(TUNE_MAX_USERS, len(valid_users)), replace=False).tolist())
    best, tuning = tune_all(train_sub, valid, tune_users, quick)
    return best, tuning.assign(tune_run=run_tag(split, seed))


def evaluate_run(best: dict, train: pd.DataFrame, test: pd.DataFrame, seed: int,
                 rating_metrics: bool) -> dict:
    """Fit mọi model trên train của một lượt và đánh giá một lần trên test.

    Trả về dict: results, per_user, groups, explain (độ phủ giải thích), assoc (model luật đã fit).
    """
    models = build_models(best, seed=seed)
    recs: dict = {}
    results, per_user = compare_models(models, train, test, ks=config.TOP_K_LIST,
                                       rating_metrics=rating_metrics, return_per_user=True, recs_out=recs)
    by_name = {m.name: m for m in models}
    assoc = by_name["AssocRule"]
    rule_models = {name: by_name[name] for name in ("AssocRule", "AdaptiveRule")}
    return {"results": results, "per_user": per_user, "groups": user_group_metrics(per_user, train),
            "explain": explanation_coverage(recs, rule_models), "assoc": assoc}


def _run_dir(quick: bool, rating_metrics: bool) -> Path:
    name = f"{config.DATASET}_{RUNS_VERSION}" + ("_quick" if quick else "") + ("_rating" if rating_metrics else "")
    return utils.ensure_dir(config.RESULTS_DIR / "runs" / name)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def significance_pooled(per_user_main: pd.DataFrame, by_run: pd.DataFrame, reference: str = "AssocRule",
                        alpha: float = 0.05) -> pd.DataFrame:
    """Kiểm định chính: Wilcoxon trên NDCG@TOP_K trung bình qua các seed của từng user, hiệu chỉnh Holm.

    Thêm cột n_runs_significant: số seed mà kiểm định riêng của seed đó (đã Holm) có p < alpha
    và cùng chiều với hiệu trung bình gộp.
    """
    sig = significance(average_per_user(per_user_main), reference)
    if sig.empty or by_run.empty:
        return sig
    counts = []
    for _, row in sig.iterrows():
        runs = by_run[by_run["model_b"] == row["model_b"]]
        same_sign = np.sign(runs["mean_diff"]) == np.sign(row["mean_diff"])
        counts.append(int(((runs["p_holm"] < alpha) & same_sign).sum()))
    return sig.assign(n_runs_significant=counts, n_runs=by_run["run"].nunique())


def main(quick: bool = False, rating_metrics: bool = False, seeds: list | None = None,
         temporal: bool = True, tune_per_seed: bool = False, fresh: bool = False,
         cold_start: bool = True) -> None:
    """Chạy giao thức nhiều seed, lưu kết quả từng lượt, gộp mean ± std, kiểm định và vẽ hình."""
    seeds = list(config.SEEDS if seeds is None else seeds)
    ratings = load_all_ratings()
    _, _, movies = load_processed()
    logger.info("Bộ dữ liệu %s: %d rating, %d user. Seed: %s, thêm chia thời gian: %s",
                config.DATASET, len(ratings), ratings[config.COL_USER].nunique(), seeds, temporal)

    runs = [(config.MAIN_SPLIT, s) for s in seeds]
    if temporal:
        runs.append((config.ROBUSTNESS_SPLIT, config.SEEDS[0]))    # chia thời gian không phụ thuộc seed
    run_dir = _run_dir(quick, rating_metrics)

    tuning_all, best_rows = [], []
    shared_best = None
    res_all, pu_all, grp_all, sig_runs, exp_all, cold_all = [], [], [], [], [], []
    # Ví dụ giải thích lấy từ lượt chia chính với seed đầu của config (cố định dù chạy --seeds nào)
    explain_path = run_dir / f"{run_tag(config.MAIN_SPLIT, config.SEEDS[0])}_explanations.csv"

    for split, seed in runs:
        tag = run_tag(split, seed)
        paths = {k: run_dir / f"{tag}_{k}" for k in ("comparison.csv", "per_user.parquet", "groups.csv",
                                                       "significance.csv", "explain_coverage.csv", "best_params.json")}
        cold_path = run_dir / f"{tag}_cold_start.csv"
        if not fresh and all(p.is_file() for p in paths.values()):
            logger.info("[%s] dùng lại kết quả đã lưu trong %s", tag, run_dir)
            results, groups = pd.read_csv(paths["comparison.csv"]), pd.read_csv(paths["groups.csv"])
            per_user, sig = pd.read_parquet(paths["per_user.parquet"]), pd.read_csv(paths["significance.csv"])
            explain = pd.read_csv(paths["explain_coverage.csv"])
            best = _load_json(paths["best_params.json"])
        else:
            utils.set_seed(seed)
            train, test = make_split(ratings, split=split, seed=seed)
            logger.info("[%s] train %d dòng, test %d dòng", tag, len(train), len(test))

            # Tune: một lần trên seed đầu của phép chia chính (mặc định) hoặc riêng cho từng lượt
            if tune_per_seed or shared_best is None:
                tune_split = split if tune_per_seed else config.MAIN_SPLIT
                tune_seed = seed if tune_per_seed else config.SEEDS[0]   # cố định để các phiên chạy khớp nhau
                best_file = run_dir / f"tune_{run_tag(tune_split, tune_seed)}.json"
                if not fresh and best_file.is_file():
                    best = _load_json(best_file)
                    logger.info("[%s] dùng lại tham số đã tune: %s", tag, best_file.name)
                else:
                    tune_train = train if (tune_split, tune_seed) == (split, seed) else \
                        make_split(ratings, split=tune_split, seed=tune_seed)[0]
                    best, tuning = tune_on(tune_train, tune_split, tune_seed, quick)
                    _save_json(best, best_file)
                    tuning.to_csv(run_dir / f"tune_{run_tag(tune_split, tune_seed)}.csv", index=False)
                if not tune_per_seed:
                    shared_best = best
            else:
                best = shared_best

            out = evaluate_run(best, train, test, seed, rating_metrics)
            results, per_user, groups, explain = out["results"], out["per_user"], out["groups"], out["explain"]
            sig = significance(per_user)
            results.to_csv(paths["comparison.csv"], index=False)
            per_user.to_parquet(paths["per_user.parquet"], index=False)
            groups.to_csv(paths["groups.csv"], index=False)
            sig.to_csv(paths["significance.csv"], index=False)
            explain.to_csv(paths["explain_coverage.csv"], index=False)
            _save_json(best, paths["best_params.json"])

            if run_tag(split, seed) == explain_path.name.removesuffix("_explanations.csv"):
                sample_users = sorted(test[config.COL_USER].unique())[:5]
                explanation_examples(out["assoc"], movies, sample_users).to_csv(explain_path, index=False)

        if shared_best is None and not tune_per_seed:
            shared_best = best
        meta = {"split": split, "seed": seed}
        if cold_start and split == config.MAIN_SPLIT:
            if fresh or not cold_path.is_file():
                logger.info("[%s] mô phỏng người dùng mới, n = %s", tag, config.COLD_START_NS)
                train, test = make_split(ratings, split=split, seed=seed)
                evaluate_cold_start(build_cold_start_models(best), train, test, seed=seed).to_csv(cold_path, index=False)
            cold_all.append(pd.read_csv(cold_path).assign(**meta))
        exp_all.append(explain.assign(**meta))
        res_all.append(results.assign(**meta))
        pu_all.append(per_user.assign(**meta))
        grp_all.append(groups.assign(**meta))
        sig_runs.append(sig.assign(run=tag, **meta))
        best_rows.extend({"run": tag, "model": k, "best_params": str(v)} for k, v in best.items())

    # ---- Gộp và lưu ----
    for f in sorted(run_dir.glob("tune_*.csv")):
        tuning_all.append(pd.read_csv(f))
    if tuning_all:
        utils.save_result(pd.concat(tuning_all, ignore_index=True), "tuning_results")
    utils.save_result(pd.DataFrame(best_rows), "best_params")

    runs_df = pd.concat(res_all, ignore_index=True)
    per_user_df = pd.concat(pu_all, ignore_index=True)
    groups_df = pd.concat(grp_all, ignore_index=True)
    sig_runs_df = pd.concat(sig_runs, ignore_index=True)
    is_main = runs_df["split"] == config.MAIN_SPLIT

    summary = aggregate_runs(runs_df[is_main])
    utils.save_result(runs_df, "model_comparison_runs")
    utils.save_result(summary, "model_comparison")                 # mean (tên cột gốc) + <metric>_std
    utils.save_result(runs_df[~is_main], "model_comparison_temporal")
    utils.ensure_dir(config.RESULTS_DIR)
    per_user_df.to_parquet(config.RESULTS_DIR / "per_user_metrics.parquet", index=False)

    sig_main = sig_runs_df[sig_runs_df["split"] == config.MAIN_SPLIT]
    utils.save_result(significance_pooled(per_user_df[per_user_df["split"] == config.MAIN_SPLIT], sig_main),
                      "significance_tests")
    utils.save_result(sig_runs_df, "significance_by_run")

    groups_main = groups_df[groups_df["split"] == config.MAIN_SPLIT]
    utils.save_result(aggregate_runs(groups_main, by=["user_group", "model"]), "user_group_metrics")
    utils.save_result(groups_df, "user_group_metrics_runs")

    explain_df = pd.concat(exp_all, ignore_index=True)
    explain_main = explain_df[explain_df["split"] == config.MAIN_SPLIT]
    utils.save_result(aggregate_runs(explain_main, by=["rule_set", "model", "k"]), "explanation_coverage")
    if cold_all:
        cold_summary = aggregate_runs(pd.concat(cold_all, ignore_index=True), by=["model", "n_items"])
        utils.save_result(cold_summary, "cold_start_simulation")
        utils.save_fig(V.plot_cold_start_curve(cold_summary, "ndcg"), "fig_eval_cold_start_curve")
    if explain_path.is_file():
        utils.save_result(pd.read_csv(explain_path), "explanation_examples")

    # ---- Hình (phép chia chính: mean, thanh sai số = std qua seed) ----
    utils.save_fig(V.plot_model_comparison(summary), "fig_eval_model_comparison")
    utils.save_fig(V.plot_metric_vs_k(summary, "ndcg"), "fig_eval_ndcg_vs_k")
    utils.save_fig(V.plot_cold_start(aggregate_runs(groups_main, by=["user_group", "model"]), "ndcg"),
                   "fig_eval_user_groups")
    utils.save_fig(V.plot_accuracy_vs_diversity(summary, x="coverage", y="ndcg"), "fig_eval_ndcg_vs_coverage")
    if (~is_main).any():
        utils.save_fig(V.plot_split_comparison(summary, runs_df[~is_main], "ndcg"), "fig_eval_random_vs_temporal")

    cols = ["model", "precision", "recall", "ndcg", "ndcg_std", "coverage", "long_tail_share", "fallback_rate",
            "rule_user_coverage", "latency_ms_p95", "n_seeds"]
    view = summary[summary["k"] == config.TOP_K][[c for c in cols if c in summary.columns]]
    logger.info("Kết quả tại K=%d (mean qua %d seed):\n%s", config.TOP_K, len(seeds), view.to_string(index=False))
    logger.info("Đã lưu kết quả vào %s và %s", config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune, huấn luyện và đánh giá các recommender.")
    parser.add_argument("--quick", action="store_true", help="chỉ thử giá trị đầu của mỗi lưới tham số")
    parser.add_argument("--rating-metrics", action="store_true", help="tính thêm RMSE/MAE (chậm trên ml-1m)")
    parser.add_argument("--seeds", type=int, nargs="+", help=f"các seed chia ngẫu nhiên (mặc định {config.SEEDS})")
    parser.add_argument("--no-temporal", action="store_true", help="bỏ lượt chia theo thời gian")
    parser.add_argument("--tune-per-seed", action="store_true", help="tune riêng cho từng lượt chạy")
    parser.add_argument("--fresh", action="store_true", help="không dùng lại kết quả từng lượt đã lưu")
    parser.add_argument("--no-cold-start", action="store_true", help="bỏ phần mô phỏng người dùng mới")
    args = parser.parse_args()
    main(quick=args.quick, rating_metrics=args.rating_metrics, seeds=args.seeds, temporal=not args.no_temporal,
         tune_per_seed=args.tune_per_seed, fresh=args.fresh, cold_start=not args.no_cold_start)
