"""Bước 9: Trực quan hóa. Mọi hàm nhận dữ liệu và trả về matplotlib Figure (lưu bằng utils.save_fig). Người phụ trách: B (EDA), C (benchmark), D (luật), A (so sánh model)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .config import COL_RATING


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame thiếu các cột bắt buộc: {', '.join(missing)}")


def _show_no_data(ax: plt.Axes) -> None:
    ax.text(
        0.5, 0.5, "Không có dữ liệu", ha="center", va="center", transform=ax.transAxes
    )
    ax.set_axis_off()


# ---- EDA (B) ----


def plot_rating_hist(rating_dist: pd.DataFrame) -> Figure:
    """Biểu đồ cột phân bố rating."""
    _require_columns(rating_dist, [COL_RATING, "count"])
    fig, ax = plt.subplots(figsize=(8, 5))
    if rating_dist.empty:
        _show_no_data(ax)
    else:
        ax.bar(
            rating_dist[COL_RATING], rating_dist["count"], width=0.4, color="steelblue"
        )
        ax.set_xticks(rating_dist[COL_RATING])
        ax.set_xlabel("Rating")
        ax.set_ylabel("Số lượt rating")
        ax.set_title("Phân bố rating")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_ratings_per_user(counts: pd.Series) -> Figure:
    """Histogram số rating mỗi user (thang log nếu cần)."""
    values = pd.to_numeric(counts, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    if values.empty:
        _show_no_data(ax)
    else:
        ax.hist(values, bins="auto", color="steelblue", edgecolor="white")
        ax.set_xlabel("Số rating / user")
        ax.set_ylabel("Số user")
        ax.set_title("Phân bố số rating theo user")
        ax.grid(axis="y", alpha=0.25)
        if values.max() / max(values.min(), 1) >= 100:
            ax.set_yscale("log")
    fig.tight_layout()
    return fig


def plot_long_tail(counts: pd.Series | pd.DataFrame) -> Figure:
    """Đường cong long-tail (hạng phim vs số rating, và tỉ lệ tích lũy)."""
    if isinstance(counts, pd.Series):
        sorted_counts = counts.sort_values(ascending=False, kind="stable")
        total_ratings = sorted_counts.sum()
        curve = pd.DataFrame(
            {
                "movie_rank": range(1, len(sorted_counts) + 1),
                "rating_count": sorted_counts.to_numpy(),
                "cumulative_rating_share": (
                    sorted_counts.cumsum() / total_ratings
                    if total_ratings
                    else sorted_counts.astype(float)
                ).to_numpy(),
                "movie_share": (
                    pd.Series(range(1, len(sorted_counts) + 1), dtype="float64")
                    .div(len(sorted_counts))
                    .to_numpy()
                    if len(sorted_counts)
                    else []
                ),
            }
        )
    else:
        _require_columns(
            counts,
            [
                "movie_rank",
                "rating_count",
                "cumulative_rating_share",
                "movie_share",
            ],
        )
        curve = counts

    fig, ax = plt.subplots(figsize=(9, 5))
    if curve.empty:
        _show_no_data(ax)
    else:
        ax.plot(curve["movie_rank"], curve["rating_count"], color="steelblue")
        ax.set_xlabel("Hạng phim (phổ biến đến ít phổ biến)")
        ax.set_ylabel("Số lượt rating")
        ax.set_title("Phân bố long-tail của lượt rating")
        if (curve["rating_count"] > 0).all():
            ax.set_yscale("log")
        ax.grid(alpha=0.25)

        cumulative_ax = ax.twinx()
        cumulative_ax.plot(
            curve["movie_rank"],
            curve["cumulative_rating_share"],
            color="darkorange",
            label="Tỷ lệ rating tích lũy",
        )
        cumulative_ax.axhline(0.8, color="darkorange", linestyle="--", alpha=0.6)
        cumulative_ax.set_ylabel("Tỷ lệ rating tích lũy")
        cumulative_ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(
            [ax.lines[0], cumulative_ax.lines[0]],
            ["Số lượt rating", "Tỷ lệ rating tích lũy"],
            loc="center right",
        )
    fig.tight_layout()
    return fig


def plot_genre_bar(genre_stats: pd.DataFrame) -> Figure:
    """Bar chart số phim/rating trung bình theo thể loại."""
    _require_columns(genre_stats, ["genre", "movie_count", "mean_rating"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if genre_stats.empty:
        _show_no_data(ax)
    else:
        stats = genre_stats.sort_values("movie_count", ascending=False)
        positions = range(len(stats))
        ax.bar(positions, stats["movie_count"], color="steelblue", label="Số phim")
        ax.set_xticks(list(positions), stats["genre"], rotation=45, ha="right")
        ax.set_xlabel("Thể loại")
        ax.set_ylabel("Số phim")
        ax.set_title("Số phim và rating trung bình theo thể loại")
        rating_ax = ax.twinx()
        rating_ax.plot(
            list(positions),
            stats["mean_rating"],
            color="darkorange",
            marker="o",
            label="Rating trung bình",
        )
        rating_ax.set_ylabel("Rating trung bình")
        rating_ax.set_ylim(0, 5)
        ax.legend(loc="upper left")
        rating_ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_genre_heatmap(cooc: pd.DataFrame) -> Figure:
    """Heatmap đồng xuất hiện thể loại."""
    fig, ax = plt.subplots(
        figsize=(max(7, len(cooc.columns) * 0.65), max(6, len(cooc) * 0.55))
    )
    if cooc.empty:
        _show_no_data(ax)
    else:
        sns.heatmap(
            cooc,
            annot=len(cooc) <= 15,
            fmt="d",
            cmap="Blues",
            square=True,
            ax=ax,
        )
        ax.set_title("Số phim đồng thời thuộc hai thể loại")
        ax.set_xlabel("Thể loại")
        ax.set_ylabel("Thể loại")
    fig.tight_layout()
    return fig


def plot_ratings_over_time(ts_df: pd.DataFrame) -> Figure:
    """Đường số rating theo thời gian."""
    _require_columns(ts_df, ["date", "rating_count"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if ts_df.empty:
        _show_no_data(ax)
    else:
        ordered = ts_df.copy()
        ordered["date"] = pd.to_datetime(ordered["date"], errors="coerce")
        ordered = ordered.dropna(subset=["date"]).sort_values("date")
        if ordered.empty:
            _show_no_data(ax)
        else:
            ax.plot(
                ordered["date"],
                ordered["rating_count"],
                color="steelblue",
                marker="o",
                markersize=3,
            )
            ax.set_xlabel("Thời gian")
            ax.set_ylabel("Số lượt rating")
            ax.set_title("Số lượt rating theo thời gian")
            ax.tick_params(axis="x", labelrotation=45)
            ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ---- Frequent itemsets (C) ----


def plot_itemset_sizes(freq: pd.DataFrame) -> Figure:
    """Số itemset theo độ dài."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if freq.empty or "itemsets" not in freq.columns:
        _show_no_data(ax)
    else:
        counts = freq["itemsets"].map(len).value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color="steelblue")
        for idx, val in enumerate(counts.values):
            ax.text(idx, val, str(val), ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("Độ dài itemset (k)")
        ax.set_ylabel("Số lượng tập phổ biến")
        ax.set_title("Số lượng tập phổ biến theo độ dài")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_benchmark(bench_df: pd.DataFrame) -> Figure:
    """Thời gian chạy, RAM, số itemset theo min_support cho từng thuật toán."""
    _require_columns(
        bench_df, ["algorithm", "min_support", "time_sec", "memory_mb", "num_itemsets"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    if bench_df.empty:
        for ax in axes:
            _show_no_data(ax)
        fig.tight_layout()
        return fig

    ordered = bench_df.sort_values("min_support", ascending=False)
    metrics = [
        ("time_sec", "Thời gian chạy (giây)", "Thời gian theo min_support"),
        ("memory_mb", "RAM đỉnh cấp phát (MB)", "RAM theo min_support"),
        ("num_itemsets", "Số lượng itemset", "Số tập phổ biến theo min_support"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics):
        for algo, grp in ordered.groupby("algorithm"):
            ax.plot(
                grp["min_support"],
                grp[col],
                marker="o",
                label=algo,
            )
        ax.invert_xaxis()
        ax.set_xlabel("min_support")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    return fig


def plot_support_distribution(freq: pd.DataFrame) -> Figure:
    """Phân bố support của các itemset."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if freq.empty or "support" not in freq.columns:
        _show_no_data(ax)
    else:
        ax.hist(freq["support"], bins=30, color="steelblue", edgecolor="white")
        ax.set_xlabel("Support")
        ax.set_ylabel("Số lượng itemset")
        ax.set_title("Phân bố giá trị support của tập phổ biến")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# ---- Luật (D) ----


def plot_rules_scatter(rules):
    """Scatter support-confidence, màu theo lift."""
    raise NotImplementedError


def plot_rules_network(rules, movies, top_n: int = 30):
    """Đồ thị mạng (networkx) giữa các phim theo luật mạnh nhất."""
    raise NotImplementedError


def plot_rules_heatmap(rules):
    """Heatmap antecedent x consequent theo lift."""
    raise NotImplementedError


def plot_sensitivity(sens_df):
    """Số luật theo min_conf và min_lift."""
    raise NotImplementedError


# ---- Recommender (A) ----


def plot_model_comparison(results_df):
    """Bar chart so sánh các model theo metric."""
    raise NotImplementedError


def plot_metric_vs_k(results_df):
    """Đường metric theo k cho từng model."""
    raise NotImplementedError


def plot_cold_start(group_df):
    """Hiệu năng theo nhóm user ít/nhiều lịch sử."""
    raise NotImplementedError


def plot_accuracy_vs_diversity(results_df):
    """Scatter đánh đổi giữa độ chính xác và độ đa dạng/phủ."""
    raise NotImplementedError
