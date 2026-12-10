"""Bước 2: Phân tích khám phá dữ liệu (EDA). Người phụ trách: B. Hàm trả về DataFrame/số liệu; việc vẽ nằm ở visualization.py."""

from __future__ import annotations

import math

import pandas as pd

from .config import (
    COL_GENRES,
    COL_ITEM,
    COL_RATING,
    COL_TITLE,
    COL_TS,
    COL_USER,
    MIN_MOVIE_RATINGS,
    MIN_USER_RATINGS,
    RELEVANT_THRESHOLD,
)


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame thiếu các cột bắt buộc: {', '.join(missing)}")


def _as_datetimes(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, unit="s", errors="coerce")
    return pd.to_datetime(values, errors="coerce")


def _genres(value: object) -> list[str]:
    if not isinstance(value, str) or not value or value == "(no genres listed)":
        return []
    return list(
        dict.fromkeys(
            genre
            for genre in value.split("|")
            if genre and genre != "(no genres listed)"
        )
    )


def basic_info(df: pd.DataFrame) -> dict:
    """Số user, số phim, số rating, số giá trị thiếu, số dòng trùng, khoảng thời gian."""
    _require_columns(df, [COL_USER, COL_ITEM, COL_RATING, COL_TS])
    timestamps = _as_datetimes(df[COL_TS])
    valid_timestamps = timestamps.dropna()

    return {
        "n_users": int(df[COL_USER].nunique()),
        "n_movies": int(df[COL_ITEM].nunique()),
        "n_ratings": int(len(df)),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "time_start": valid_timestamps.min() if not valid_timestamps.empty else pd.NaT,
        "time_end": valid_timestamps.max() if not valid_timestamps.empty else pd.NaT,
    }


def sparsity(df: pd.DataFrame) -> float:
    """Độ thưa = 1 - n_ratings / (n_users * n_movies)."""
    _require_columns(df, [COL_USER, COL_ITEM, COL_RATING])
    n_cells = df[COL_USER].nunique() * df[COL_ITEM].nunique()
    if n_cells == 0:
        return 0.0
    return float(1 - len(df) / n_cells)


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Đếm số rating theo từng mức 0.5..5.0, kèm trung bình và trung vị."""
    _require_columns(df, [COL_RATING])
    ratings = pd.to_numeric(df[COL_RATING], errors="coerce")
    levels = [step / 2 for step in range(1, 11)]
    counts = ratings.value_counts().reindex(levels, fill_value=0)
    return pd.DataFrame(
        {
            "rating": levels,
            "count": counts.to_numpy(dtype="int64"),
            "mean_rating": ratings.mean(),
            "median_rating": ratings.median(),
        }
    )


def ratings_per_user(df: pd.DataFrame) -> pd.Series:
    """Số rating của mỗi user (để xem min/median/max và phân bố)."""
    _require_columns(df, [COL_USER, COL_RATING])
    return df.groupby(COL_USER, sort=False)[COL_RATING].count().rename("rating_count")


def ratings_per_movie(df: pd.DataFrame) -> pd.Series:
    """Số rating của mỗi phim, thể hiện hiện tượng long-tail."""
    _require_columns(df, [COL_ITEM, COL_RATING])
    return df.groupby(COL_ITEM, sort=False)[COL_RATING].count().rename("rating_count")


def long_tail_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Đường cong tích lũy: bao nhiêu % phim chiếm 80% tổng lượt rating."""
    counts = ratings_per_movie(df).sort_values(ascending=False, kind="stable")
    total_ratings = int(counts.sum())
    cumulative = counts.cumsum()
    return pd.DataFrame(
        {
            COL_ITEM: counts.index.to_list(),
            "rating_count": counts.to_numpy(dtype="int64"),
            "movie_rank": range(1, len(counts) + 1),
            "cumulative_ratings": cumulative.to_numpy(dtype="int64"),
            "cumulative_rating_share": (
                cumulative / total_ratings
                if total_ratings
                else cumulative.astype(float)
            ).to_numpy(),
            "movie_share": (
                pd.Series(range(1, len(counts) + 1), dtype="float64") / len(counts)
                if len(counts)
                else pd.Series(dtype="float64")
            ).to_numpy(),
        }
    )


def genre_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Số phim, số rating và rating trung bình theo từng thể loại."""
    _require_columns(df, [COL_ITEM, COL_GENRES, COL_RATING])
    expanded = df[[COL_ITEM, COL_GENRES, COL_RATING]].copy()
    expanded[COL_GENRES] = expanded[COL_GENRES].map(_genres)
    expanded = expanded.explode(COL_GENRES).dropna(subset=[COL_GENRES])
    if expanded.empty:
        return pd.DataFrame(
            columns=["genre", "movie_count", "rating_count", "mean_rating"]
        )

    result = (
        expanded.groupby(COL_GENRES, sort=True)
        .agg(
            movie_count=(COL_ITEM, "nunique"),
            rating_count=(COL_RATING, "count"),
            mean_rating=(COL_RATING, "mean"),
        )
        .reset_index()
        .rename(columns={COL_GENRES: "genre"})
    )
    return result


def genre_cooccurrence(df: pd.DataFrame) -> pd.DataFrame:
    """Ma trận số phim chứa đồng thời hai thể loại (cho heatmap)."""
    _require_columns(df, [COL_ITEM, COL_GENRES])
    movie_genres = df[[COL_ITEM, COL_GENRES]].drop_duplicates(COL_ITEM)
    genre_sets = movie_genres[COL_GENRES].map(_genres)
    all_genres = sorted({genre for genres in genre_sets for genre in genres})
    matrix = pd.DataFrame(0, index=all_genres, columns=all_genres, dtype="int64")

    for genres in genre_sets:
        for genre in genres:
            for other_genre in genres:
                matrix.at[genre, other_genre] += 1
    matrix.index.name = "genre"
    matrix.columns.name = "genre"
    return matrix


def ratings_over_time(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Số rating theo tháng hoặc năm."""
    _require_columns(df, [COL_TS])
    timestamps = _as_datetimes(df[COL_TS]).dropna()
    if timestamps.empty:
        return pd.DataFrame(columns=["date", "rating_count"])

    periods = timestamps.dt.to_period(freq)
    counts = periods.value_counts().sort_index()
    return pd.DataFrame(
        {
            "date": counts.index.to_timestamp(),
            "rating_count": counts.to_numpy(dtype="int64"),
        }
    )


def rating_by_release_year(df: pd.DataFrame) -> pd.DataFrame:
    """Rating trung bình và số lượng theo năm phát hành."""
    _require_columns(df, [COL_RATING])
    if "year" in df.columns:
        years = pd.to_numeric(df["year"], errors="coerce")
    elif COL_TITLE in df.columns:
        years = pd.to_numeric(
            df[COL_TITLE]
            .astype("string")
            .str.extract(r"\((\d{4})\)\s*$", expand=False),
            errors="coerce",
        )
    else:
        raise ValueError(f"DataFrame cần có cột 'year' hoặc '{COL_TITLE}'")

    rows = pd.DataFrame({"year": years, COL_RATING: df[COL_RATING]})
    rows = rows.dropna(subset=["year"])
    if rows.empty:
        return pd.DataFrame(columns=["year", "mean_rating", "rating_count"])

    return (
        rows.groupby("year", sort=True)
        .agg(mean_rating=(COL_RATING, "mean"), rating_count=(COL_RATING, "count"))
        .reset_index()
    )


def top_movies(df: pd.DataFrame, min_votes: int = 50, n: int = 20) -> pd.DataFrame:
    """Top phim theo rating trung bình, chỉ xét phim có từ min_votes rating trở lên."""
    _require_columns(df, [COL_ITEM, COL_RATING])
    if min_votes < 0 or n < 0:
        raise ValueError("min_votes và n phải lớn hơn hoặc bằng 0")

    aggregations: dict[str, tuple[str, str]] = {
        "mean_rating": (COL_RATING, "mean"),
        "rating_count": (COL_RATING, "count"),
    }
    if COL_TITLE in df.columns:
        aggregations[COL_TITLE] = (COL_TITLE, "first")
    if COL_GENRES in df.columns:
        aggregations[COL_GENRES] = (COL_GENRES, "first")

    result = df.groupby(COL_ITEM, sort=False).agg(**aggregations).reset_index()
    result = result[result["rating_count"] >= min_votes]
    result = result.sort_values(
        ["mean_rating", "rating_count", COL_ITEM],
        ascending=[False, False, True],
        kind="stable",
    )
    return result.head(n).reset_index(drop=True)


def user_bias_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Rating trung bình mỗi user để phát hiện user dễ tính / khó tính."""
    _require_columns(df, [COL_USER, COL_RATING])
    return (
        df.groupby(COL_USER, sort=False)
        .agg(
            rating_count=(COL_RATING, "count"),
            mean_rating=(COL_RATING, "mean"),
            median_rating=(COL_RATING, "median"),
        )
        .reset_index()
    )


def suggest_thresholds(df: pd.DataFrame) -> dict:
    """Gợi ý ngưỡng RELEVANT_THRESHOLD, MIN_USER_RATINGS, MIN_MOVIE_RATINGS dựa trên kết quả EDA."""
    user_counts = ratings_per_user(df)
    movie_counts = ratings_per_movie(df)
    suggested_user_min = (
        max(MIN_USER_RATINGS, math.ceil(user_counts.quantile(0.25)))
        if not user_counts.empty
        else MIN_USER_RATINGS
    )
    suggested_movie_min = (
        max(MIN_MOVIE_RATINGS, math.ceil(movie_counts.quantile(0.25)))
        if not movie_counts.empty
        else MIN_MOVIE_RATINGS
    )
    return {
        "RELEVANT_THRESHOLD": RELEVANT_THRESHOLD,
        "MIN_USER_RATINGS": int(suggested_user_min),
        "MIN_MOVIE_RATINGS": int(suggested_movie_min),
    }
