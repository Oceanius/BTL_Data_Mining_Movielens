"""Chạy bước 6: sinh và phân tích luật. Chạy: python scripts/run_rules.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # để import được package src khi chạy từ scripts/

import pandas as pd

from src import config, rules as R, utils, visualization as V
from src.preprocessing import load_processed
from src.recommenders.assoc_rule import build_transactions, mine_frequent_itemsets


def _csv_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ 2 cột frozenset (đã có bản chữ trong antecedents_str/consequents_str) để lưu CSV gọn."""
    return df.drop(columns=["antecedents", "consequents"], errors="ignore")


def main():
    """Sinh luật, thêm metric, lọc, bỏ dư thừa, xuất top luật và bảng sensitivity ra reports/results/."""
    train, _, movies = load_processed()

    # (1) giao dịch -> tập phổ biến (gọi phần của C)
    tx = build_transactions(train, config.RELEVANT_THRESHOLD, config.TOP_N_ITEMS)
    freq = mine_frequent_itemsets(tx, config.DEFAULT_MIN_SUPPORT, "fpgrowth", config.MAX_ITEMSET_LEN)
    print(f"[rules] {len(tx)} giao dịch, {len(freq)} tập phổ biến (min_support={config.DEFAULT_MIN_SUPPORT})")

    # (2) sinh luật + độ đo
    all_rules = R.generate_rules(freq, "confidence", config.MIN_CONF, n_transactions=len(tx))
    print(f"[rules] {len(all_rules)} luật với confidence >= {config.MIN_CONF}")

    # (3) lọc theo lift, giữ luật 1 phim ở vế phải, bỏ luật dư thừa
    flt = R.filter_rules(all_rules, config.MIN_CONF, config.MIN_LIFT,
                         max_antecedent_len=config.MAX_ITEMSET_LEN - 1, single_consequent=True)
    final = R.remove_redundant_rules(flt)
    print(f"[rules] sau lọc lift >= {config.MIN_LIFT}: {len(flt)} | sau bỏ dư thừa: {len(final)}")
    if final.empty:
        print("[rules] Không còn luật nào: hãy giảm DEFAULT_MIN_SUPPORT/MIN_CONF/MIN_LIFT trong config.py")
        return

    # (4) diễn giải: tên phim, franchise, luật bất ngờ
    readable = R.group_rules_by_franchise(R.rules_to_readable(final, movies), movies)
    surprising = R.rules_to_readable(R.find_surprising_rules(final, movies, n=20), movies)

    # (5) lưu bảng kết quả (reports/results/*.csv)
    utils.save_result(_csv_ready(readable), "rules_filtered")
    utils.save_result(_csv_ready(R.top_rules(readable, "lift", 20)), "rules_top_lift")
    utils.save_result(_csv_ready(R.top_rules(readable, "confidence", 20)), "rules_top_confidence")
    utils.save_result(_csv_ready(surprising), "rules_surprising")
    utils.save_result(R.rule_summary_stats(final).reset_index(names="metric"), "rules_summary_stats")
    sens = R.sensitivity_analysis(freq, R.SENS_CONFS, R.SENS_LIFTS)
    utils.save_result(sens.reset_index(), "rules_sensitivity")
    share = readable["same_franchise"].mean()
    print(f"[rules] {share:.1%} luật là luật cùng franchise (hiển nhiên); {len(surprising)} luật bất ngờ")

    # (6) hình (reports/figures/fig_rules_*.png)
    utils.save_fig(V.plot_rules_scatter(final), "fig_rules_scatter")
    utils.save_fig(V.plot_rules_network(final, movies, top_n=30), "fig_rules_network")
    utils.save_fig(V.plot_rules_heatmap(final, movies), "fig_rules_heatmap")
    utils.save_fig(V.plot_sensitivity(sens), "fig_rules_sensitivity")
    print("[rules] Đã lưu kết quả vào reports/results và reports/figures")


if __name__ == "__main__":
    main()