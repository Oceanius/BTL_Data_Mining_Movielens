"""Bước 3: Tiền xử lý và chia train/test. Người phụ trách: B (split do A chạy và chia sẻ cho cả nhóm)."""
from __future__ import annotations

import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng trùng, xử lý giá trị thiếu, chuyển timestamp (giây) sang datetime."""
    raise NotImplementedError


def extract_year(df: pd.DataFrame) -> pd.DataFrame:
    """Dùng regex tách năm phát hành từ title (vd "Toy Story (1995)") thành cột year."""
    raise NotImplementedError


def split_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Tách cột genres (ngăn cách bởi dấu gạch đứng) thành cột genre_list kiểu list."""
    raise NotImplementedError


def filter_sparse(df: pd.DataFrame, min_user: int, min_movie: int) -> pd.DataFrame:
    """Lọc lặp user/phim quá ít rating cho tới khi cả hai điều kiện cùng thỏa."""
    raise NotImplementedError


def train_test_split_temporal(df: pd.DataFrame, ratio: float = 0.8) -> tuple:
    """Với mỗi user, lấy ratio rating cũ nhất vào train, phần mới nhất vào test. Trả về (train, test)."""
    raise NotImplementedError


def leave_one_out_split(df: pd.DataFrame) -> tuple:
    """Mỗi user giữ lại 1 rating mới nhất làm test, phần còn lại là train."""
    raise NotImplementedError


def build_id_maps(df: pd.DataFrame) -> tuple:
    """Tạo ánh xạ user_id, movie_id sang chỉ số 0..n-1 (và ngược lại) để dựng ma trận."""
    raise NotImplementedError


def save_processed(train: pd.DataFrame, test: pd.DataFrame, movies: pd.DataFrame) -> None:
    """Lưu train/test/movies ra data/processed/*.parquet."""
    raise NotImplementedError


def load_processed() -> tuple:
    """Đọc lại (train, test, movies) từ data/processed. Mọi thành viên dùng hàm này, không tự chia lại."""
    raise NotImplementedError
