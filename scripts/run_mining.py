"""Chạy bước 4-5: tạo giao dịch, khai phá, benchmark. Chạy: python scripts/run_mining.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.config import (
    COL_GENRES,
    COL_ITEM,
    DEFAULT_MIN_SUPPORT,
    MAX_ITEMSET_LEN,
    MIN_SUPPORT_GRID,
    RELEVANT_THRESHOLD,
    SEED,
    TOP_N_ITEMS,
)
from src.mining import (
    benchmark,
    check_same_result,
    closed_itemsets,
    compare_rating_thresholds,
    itemsets_by_length,
    itemsets_to_readable,
    maximal_itemsets,
    run_apriori,
    run_eclat,
    run_fpgrowth,
)
from src.preprocessing import load_processed
from src.transactions import (
    build_genre_transactions,
    build_session_transactions,
    build_user_transactions,
    limit_to_top_items,
    to_onehot,
    transaction_stats,
)
from src.utils import get_logger, save_fig, save_result, set_seed
from src.visualization import (
    plot_benchmark,
    plot_itemset_sizes,
    plot_support_distribution,
)


def main() -> None:
    """Dựng transactions từ train, chạy Apriori/FP-Growth/Eclat theo MIN_SUPPORT_GRID, lưu benchmark và itemsets."""
    set_seed(SEED)
    logger = get_logger("run_mining")

    train, _, movies = load_processed()
    logger.info("Đã nạp train (%d dòng) và movies (%d phim).", len(train), len(movies))

    # 1. Tạo 3 loại giao dịch và ghi nhận thống kê
    user_tx_raw = build_user_transactions(train, threshold=RELEVANT_THRESHOLD)
    user_tx = limit_to_top_items(user_tx_raw, top_n=TOP_N_ITEMS)

    train_with_genres = (
        train
        if COL_GENRES in train.columns
        else train.merge(movies[[COL_ITEM, COL_GENRES]], on=COL_ITEM, how="left")
    )
    genre_tx = build_genre_transactions(train_with_genres, threshold=RELEVANT_THRESHOLD)
    session_tx = build_session_transactions(
        train, gap_hours=24.0, threshold=RELEVANT_THRESHOLD
    )

    stats_df = pd.DataFrame(
        [
            {"type": "user_all", **transaction_stats(user_tx_raw)},
            {"type": f"user_top_{TOP_N_ITEMS}", **transaction_stats(user_tx)},
            {"type": "genre", **transaction_stats(genre_tx)},
            {"type": "session_24h", **transaction_stats(session_tx)},
        ]
    )
    save_result(stats_df, "transaction_stats")
    logger.info("Thống kê giao dịch:\n%s", stats_df.to_string(index=False))

    # 2. Chạy và đối chiếu 3 thuật toán tại DEFAULT_MIN_SUPPORT
    onehot = to_onehot(user_tx)
    freq_ap = run_apriori(onehot, min_support=DEFAULT_MIN_SUPPORT, max_len=MAX_ITEMSET_LEN)
    freq_fp = run_fpgrowth(onehot, min_support=DEFAULT_MIN_SUPPORT, max_len=MAX_ITEMSET_LEN)
    freq_ec = run_eclat(user_tx, min_support=DEFAULT_MIN_SUPPORT, max_len=MAX_ITEMSET_LEN)

    assert check_same_result(freq_ap, freq_fp), "Apriori và FP-Growth không khớp!"
    assert check_same_result(freq_fp, freq_ec), "FP-Growth và Eclat không khớp!"
    logger.info(
        "Đã kiểm chứng Apriori == FP-Growth == Eclat (%d itemsets tại min_support=%.2f).",
        len(freq_fp),
        DEFAULT_MIN_SUPPORT,
    )

    # 3. Lưu tập phổ biến (định dạng đọc được + parquet chuẩn cho Phần D)
    readable = itemsets_to_readable(freq_fp, movies)
    save_result(readable, "frequent_itemsets")
    save_result(itemsets_by_length(freq_fp), "itemsets_by_length")

    closed_df = closed_itemsets(freq_fp)
    maximal_df = maximal_itemsets(freq_fp)
    save_result(itemsets_to_readable(closed_df, movies), "closed_itemsets")
    save_result(itemsets_to_readable(maximal_df, movies), "maximal_itemsets")
    logger.info(
        "Tổng: %d | Closed: %d | Maximal: %d",
        len(freq_fp),
        len(closed_df),
        len(maximal_df),
    )

    # 4. Benchmark trên MIN_SUPPORT_GRID
    bench_df = benchmark(
        user_tx,
        algos=["apriori", "fpgrowth", "eclat"],
        supports=MIN_SUPPORT_GRID,
        max_len=MAX_ITEMSET_LEN,
    )
    logger.info("Kết quả benchmark:\n%s", bench_df.to_string(index=False))

    # 5. So sánh ngưỡng rating
    thr_df = compare_rating_thresholds(
        train,
        thresholds=[3.5, 4.0, 4.5],
        min_support=DEFAULT_MIN_SUPPORT,
        top_n=TOP_N_ITEMS,
        max_len=MAX_ITEMSET_LEN,
    )
    save_result(thr_df, "rating_threshold_comparison")

    # 6. Vẽ và lưu biểu đồ Phần C
    save_fig(plot_itemset_sizes(freq_fp), "fig_c_itemset_sizes")
    save_fig(plot_benchmark(bench_df), "fig_c_benchmark")
    save_fig(plot_support_distribution(freq_fp), "fig_c_support_dist")
    logger.info("Hoàn tất bước 4-5 (Phần C). Đã lưu bảng kết quả và biểu đồ.")


if __name__ == "__main__":
    main()
