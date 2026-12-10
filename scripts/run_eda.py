"""Chạy EDA. Ví dụ: python scripts/run_eda.py --raw-dir data/raw/ml-latest-small-official"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matplotlib.figure import Figure  # noqa: E402

from src import data_loader, eda, visualization  # noqa: E402
from src.config import COL_ITEM, COL_USER, FIGURES_DIR, RESULTS_DIR  # noqa: E402


def _save_csv(table: pd.DataFrame, filename: str, *, index: bool = False) -> None:
    table.to_csv(RESULTS_DIR / filename, index=index)


def _save_figure(fig: Figure, filename: str) -> None:
    try:
        fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(raw_dir: Path | None = None) -> None:
    """Gọi các hàm trong eda.py, vẽ bằng visualization.py, lưu hình fig_eda_*.png và bảng csv."""
    if raw_dir is not None:
        data_loader.RAW_DIR = raw_dir.resolve()
    data_loader.check_raw_files()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = data_loader.merge_all()
    summary = eda.basic_info(df)
    summary["sparsity"] = eda.sparsity(df)
    _save_csv(
        pd.DataFrame({"metric": list(summary), "value": list(summary.values())}),
        "eda_summary.csv",
    )

    rating_dist = eda.rating_distribution(df)
    _save_csv(rating_dist, "eda_rating_distribution.csv")
    _save_figure(
        visualization.plot_rating_hist(rating_dist),
        "fig_eda_rating_hist.png",
    )

    user_counts = eda.ratings_per_user(df)
    _save_csv(
        user_counts.rename_axis(COL_USER).reset_index(name="rating_count"),
        "eda_ratings_per_user.csv",
    )
    _save_figure(
        visualization.plot_ratings_per_user(user_counts),
        "fig_eda_ratings_per_user.png",
    )

    movie_counts = eda.ratings_per_movie(df)
    _save_csv(
        movie_counts.rename_axis(COL_ITEM).reset_index(name="rating_count"),
        "eda_ratings_per_movie.csv",
    )
    long_tail = eda.long_tail_curve(df)
    _save_csv(long_tail, "eda_long_tail_curve.csv")
    _save_figure(
        visualization.plot_long_tail(long_tail),
        "fig_eda_long_tail.png",
    )

    genres = eda.genre_stats(df)
    _save_csv(genres, "eda_genre_stats.csv")
    _save_figure(
        visualization.plot_genre_bar(genres),
        "fig_eda_genre_bar.png",
    )

    cooccurrence = eda.genre_cooccurrence(df)
    _save_csv(cooccurrence, "eda_genre_cooccurrence.csv", index=True)
    _save_figure(
        visualization.plot_genre_heatmap(cooccurrence),
        "fig_eda_genre_heatmap.png",
    )

    time_stats = eda.ratings_over_time(df)
    _save_csv(time_stats, "eda_ratings_over_time.csv")
    _save_figure(
        visualization.plot_ratings_over_time(time_stats),
        "fig_eda_ratings_over_time.png",
    )

    _save_csv(eda.rating_by_release_year(df), "eda_rating_by_release_year.csv")
    _save_csv(eda.top_movies(df), "eda_top_movies.csv")
    _save_csv(eda.user_bias_stats(df), "eda_user_bias_stats.csv")
    _save_csv(
        pd.DataFrame(
            eda.suggest_thresholds(df).items(),
            columns=["threshold", "value"],
        ),
        "eda_suggested_thresholds.csv",
    )
    print(f"EDA complete. Tables: {RESULTS_DIR}; figures: {FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MovieLens EDA.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Raw dataset directory (defaults to config.RAW_DIR).",
    )
    main(parser.parse_args().raw_dir)
