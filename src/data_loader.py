#"""Bước 1: Đọc dữ liệu MovieLens. Người phụ trách: B."""
from __future__ import annotations

import pandas as pd

from .config import RAW_DIR


def load_ratings() -> pd.DataFrame:
    #"""Đọc ratings.csv, đổi tên cột về user_id, movie_id, rating, timestamp."""
    ratings_path = RAW_DIR / "ratings.csv"
    ratings = pd.read_csv(ratings_path)
    ratings = ratings.rename(columns={
        "userId": "user_id",
        "movieId": "movie_id",
        "rating": "rating",
        "timestamp": "timestamp",
    })

    required_columns = ["user_id", "movie_id", "rating", "timestamp"]
    missing_columns = [column for column in required_columns if column not in ratings.columns]
    if missing_columns:
        raise ValueError(
            f"ratings.csv thiếu các cột: {', '.join(missing_columns)}"
        )

    return ratings[required_columns]


def load_movies() -> pd.DataFrame:
    #"""Đọc movies.csv, đổi tên cột về movie_id, title, genres."""
    movies_path = RAW_DIR / "movies.csv"
    movies = pd.read_csv(movies_path)
    movies = movies.rename(columns={
        "movieId": "movie_id",
        "title": "title",
        "genres": "genres",
    })

    required_columns = ["movie_id", "title", "genres"]
    missing_columns = [column for column in required_columns if column not in movies.columns]
    if missing_columns:
        raise ValueError(
            f"movies.csv thiếu các cột: {', '.join(missing_columns)}"
        )

    return movies[required_columns]


def load_tags() -> pd.DataFrame:
    #"""Đọc tags.csv (tùy chọn, dùng cho phân tích mở rộng)."""
    tags_path = RAW_DIR / "tags.csv"
    tags = pd.read_csv(tags_path)
    tags = tags.rename(columns={
        "userId": "user_id",
        "movieId": "movie_id",
        "tag": "tag",
        "timestamp": "timestamp",
    })

    required_columns = ["user_id", "movie_id", "tag", "timestamp"]
    missing_columns = [column for column in required_columns if column not in tags.columns]
    if missing_columns:
        raise ValueError(
            f"tags.csv thiếu các cột: {', '.join(missing_columns)}"
        )

    return tags[required_columns]


def load_links() -> pd.DataFrame:
    #"""Đọc links.csv (imdbId, tmdbId) để lấy poster khi làm demo."""
    links_path = RAW_DIR / "links.csv"
    links = pd.read_csv(links_path)
    links = links.rename(columns={
        "movieId": "movie_id",
        "imdbId": "imdb_id",
        "tmdbId": "tmdb_id",
    })

    required_columns = ["movie_id", "imdb_id", "tmdb_id"]
    missing_columns = [column for column in required_columns if column not in links.columns]
    if missing_columns:
        raise ValueError(
            f"links.csv thiếu các cột: {', '.join(missing_columns)}"
        )

    return links[required_columns]


def merge_all() -> pd.DataFrame:
    #"""Gộp ratings với movies theo movie_id, trả về DataFrame đầy đủ cột chuẩn."""
    ratings = load_ratings()
    movies = load_movies()
    merged = ratings.merge(movies, on="movie_id", how="left")

    standard_columns = [
        "user_id",
        "movie_id",
        "rating",
        "timestamp",
        "title",
        "genres",
    ]
    return merged[standard_columns]


def check_raw_files() -> bool:
    #"""Kiểm tra các file dữ liệu thô có tồn tại trong data/raw, báo lỗi rõ ràng nếu thiếu."""
    required_files = ["ratings.csv", "movies.csv"]
    missing_files = [
        filename for filename in required_files
        if not (RAW_DIR / filename).is_file()
    ]

    if missing_files:
        missing_paths = ", ".join(str(RAW_DIR / filename) for filename in missing_files)
        raise FileNotFoundError(
            f"Raw Missing: {missing_paths}"
        )

    return True
