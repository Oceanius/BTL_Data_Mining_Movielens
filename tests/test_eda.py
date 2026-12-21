from __future__ import annotations

import pandas as pd
import pytest

from src import config, eda


@pytest.fixture
def ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            config.COL_USER: [1, 1, 2, 3],
            config.COL_ITEM: [10, 20, 10, 10],
            config.COL_RATING: [5.0, 4.0, 3.0, 4.0],
            config.COL_TS: [1577836800, 1580515200, 1583020800, 1609459200],
            config.COL_TITLE: [
                "Action Movie (2000)",
                "Drama Movie (2001)",
                "Action Movie (2000)",
                "Action Movie (2000)",
            ],
            config.COL_GENRES: [
                "Action|Comedy",
                "Comedy|Drama",
                "Action|Comedy",
                "Action|Comedy",
            ],
        }
    )


def test_basic_info_and_sparsity(ratings: pd.DataFrame) -> None:
    info = eda.basic_info(pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True))

    assert info["n_users"] == 3
    assert info["n_movies"] == 2
    assert info["n_ratings"] == 5
    assert info["n_duplicates"] == 1
    assert info["time_start"] == pd.Timestamp("2020-01-01")
    assert eda.sparsity(ratings) == pytest.approx(1 / 3)


def test_rating_and_entity_distributions(ratings: pd.DataFrame) -> None:
    distribution = eda.rating_distribution(ratings)
    assert distribution["count"].sum() == len(ratings)
    assert distribution.loc[distribution["rating"] == 4.0, "count"].item() == 2
    assert distribution["mean_rating"].iloc[0] == pytest.approx(4.0)
    assert eda.ratings_per_user(ratings).to_dict() == {1: 2, 2: 1, 3: 1}
    assert eda.ratings_per_movie(ratings).to_dict() == {10: 3, 20: 1}
    assert eda.long_tail_curve(ratings)[
        "cumulative_rating_share"
    ].tolist() == pytest.approx([0.75, 1.0])


def test_genre_statistics_and_cooccurrence(ratings: pd.DataFrame) -> None:
    stats = eda.genre_stats(ratings).set_index("genre")
    cooccurrence = eda.genre_cooccurrence(ratings)

    assert stats.loc["Action", "movie_count"] == 1
    assert stats.loc["Action", "rating_count"] == 3
    assert cooccurrence.loc["Action", "Comedy"] == 1
    assert cooccurrence.loc["Action", "Action"] == 1
    assert cooccurrence.loc["Drama", "Action"] == 0


def test_temporal_and_movie_summaries(ratings: pd.DataFrame) -> None:
    monthly = eda.ratings_over_time(ratings)
    yearly = eda.rating_by_release_year(ratings).set_index("year")
    movies = eda.top_movies(ratings, min_votes=2, n=1)

    assert monthly["rating_count"].tolist() == [1, 1, 1, 1]
    assert yearly.loc[2000, "rating_count"] == 3
    assert yearly.loc[2000, "mean_rating"] == pytest.approx(4.0)
    assert movies.iloc[0][config.COL_ITEM] == 10
    assert movies.iloc[0]["rating_count"] == 3
    assert (
        eda.user_bias_stats(ratings).set_index(config.COL_USER).loc[1, "mean_rating"]
        == 4.5
    )


def test_suggested_thresholds_use_configured_minimums(ratings: pd.DataFrame) -> None:
    thresholds = eda.suggest_thresholds(ratings)

    assert thresholds == {
        "RELEVANT_THRESHOLD": config.RELEVANT_THRESHOLD,
        "MIN_USER_RATINGS": config.MIN_USER_RATINGS,
        "MIN_MOVIE_RATINGS": config.MIN_MOVIE_RATINGS,
    }


def test_empty_and_invalid_inputs() -> None:
    empty = pd.DataFrame(
        columns=[config.COL_USER, config.COL_ITEM, config.COL_RATING, config.COL_TS]
    )
    assert eda.sparsity(empty) == 0.0
    assert eda.ratings_over_time(empty).empty
    assert eda.long_tail_curve(empty).empty
    with pytest.raises(ValueError, match="thiếu các cột"):
        eda.sparsity(pd.DataFrame({"rating": [5.0]}))


def test_model_comparison_plots_return_figures():
    """Các hàm vẽ so sánh mô hình chạy được với bảng của compare_models và evaluate_by_user_group."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from src import visualization as V

    results = pd.DataFrame({
        "model": ["A", "A", "B", "B"], "k": [5, 10, 5, 10],
        "precision": [0.1, 0.08, 0.2, 0.15], "recall": [0.1, 0.2, 0.15, 0.3],
        "ndcg": [0.1, 0.12, 0.2, 0.22], "hit_rate": [0.3, 0.4, 0.5, 0.6], "coverage": [0.5, 0.6, 0.2, 0.3],
    })
    groups = pd.DataFrame({"user_group": ["[0, 20)", "[20, 50)"] * 2, "n_users": [10, 20] * 2,
                           "ndcg": [0.1, 0.2, 0.15, 0.25], "model": ["A", "A", "B", "B"]})
    for fig in (V.plot_model_comparison(results), V.plot_metric_vs_k(results),
                V.plot_cold_start(groups), V.plot_accuracy_vs_diversity(results)):
        assert isinstance(fig, Figure)


def test_plots_with_seed_std_and_split_comparison():
    """Bảng gộp nhiều seed (có cột *_std) vẽ được thanh sai số; vẽ được hình so sánh hai cách chia."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from src import visualization as V

    summary = pd.DataFrame({
        "model": ["A", "A", "B", "B"], "k": [5, 10, 5, 10], "n_seeds": [5] * 4,
        "precision": [0.1, 0.08, 0.2, 0.15], "recall": [0.1, 0.2, 0.15, 0.3],
        "ndcg": [0.1, 0.12, 0.2, 0.22], "hit_rate": [0.3, 0.4, 0.5, 0.6],
        "precision_std": [0.01] * 4, "recall_std": [0.01] * 4, "ndcg_std": [0.02] * 4, "hit_rate_std": [0.0] * 4,
    })
    temporal = summary[["model", "k", "ndcg"]].assign(ndcg=lambda d: d["ndcg"] * 0.8)
    for fig in (V.plot_model_comparison(summary), V.plot_metric_vs_k(summary),
                V.plot_split_comparison(summary, temporal)):
        assert isinstance(fig, Figure)
