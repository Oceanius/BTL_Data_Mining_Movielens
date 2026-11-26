"""Bước 1: Đọc dữ liệu MovieLens. Người phụ trách: B."""
from __future__ import annotations

import pandas as pd


def load_ratings() -> pd.DataFrame:
    """Đọc ratings.csv, đổi tên cột về user_id, movie_id, rating, timestamp."""
    raise NotImplementedError


def load_movies() -> pd.DataFrame:
    """Đọc movies.csv, đổi tên cột về movie_id, title, genres."""
    raise NotImplementedError


def load_tags() -> pd.DataFrame:
    """Đọc tags.csv (tùy chọn, dùng cho phân tích mở rộng)."""
    raise NotImplementedError


def load_links() -> pd.DataFrame:
    """Đọc links.csv (imdbId, tmdbId) để lấy poster khi làm demo."""
    raise NotImplementedError


def merge_all() -> pd.DataFrame:
    """Gộp ratings với movies theo movie_id, trả về DataFrame đầy đủ cột chuẩn."""
    raise NotImplementedError


def check_raw_files() -> bool:
    """Kiểm tra các file dữ liệu thô có tồn tại trong data/raw, báo lỗi rõ ràng nếu thiếu."""
    raise NotImplementedError
