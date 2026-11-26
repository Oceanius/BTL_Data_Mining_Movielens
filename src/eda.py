"""Bước 2: Phân tích khám phá dữ liệu (EDA). Người phụ trách: B. Hàm trả về DataFrame/số liệu; việc vẽ nằm ở visualization.py."""
from __future__ import annotations

import pandas as pd


def basic_info(df: pd.DataFrame) -> dict:
    """Số user, số phim, số rating, số giá trị thiếu, số dòng trùng, khoảng thời gian."""
    raise NotImplementedError


def sparsity(df: pd.DataFrame) -> float:
    """Độ thưa = 1 - n_ratings / (n_users * n_movies)."""
    raise NotImplementedError


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Đếm số rating theo từng mức 0.5..5.0, kèm trung bình và trung vị."""
    raise NotImplementedError


def ratings_per_user(df: pd.DataFrame) -> pd.Series:
    """Số rating của mỗi user (để xem min/median/max và phân bố)."""
    raise NotImplementedError


def ratings_per_movie(df: pd.DataFrame) -> pd.Series:
    """Số rating của mỗi phim, thể hiện hiện tượng long-tail."""
    raise NotImplementedError


def long_tail_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Đường cong tích lũy: bao nhiêu % phim chiếm 80% tổng lượt rating."""
    raise NotImplementedError


def genre_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Số phim, số rating và rating trung bình theo từng thể loại."""
    raise NotImplementedError


def genre_cooccurrence(df: pd.DataFrame) -> pd.DataFrame:
    """Ma trận số phim chứa đồng thời hai thể loại (cho heatmap)."""
    raise NotImplementedError


def ratings_over_time(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Số rating theo tháng hoặc năm."""
    raise NotImplementedError


def rating_by_release_year(df: pd.DataFrame) -> pd.DataFrame:
    """Rating trung bình và số lượng theo năm phát hành."""
    raise NotImplementedError


def top_movies(df: pd.DataFrame, min_votes: int = 50, n: int = 20) -> pd.DataFrame:
    """Top phim theo rating trung bình, chỉ xét phim có từ min_votes rating trở lên."""
    raise NotImplementedError


def user_bias_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Rating trung bình mỗi user để phát hiện user dễ tính / khó tính."""
    raise NotImplementedError


def suggest_thresholds(df: pd.DataFrame) -> dict:
    """Gợi ý ngưỡng RELEVANT_THRESHOLD, MIN_USER_RATINGS, MIN_MOVIE_RATINGS dựa trên kết quả EDA."""
    raise NotImplementedError
