"""Hàm tiện ích dùng chung toàn dự án."""
from __future__ import annotations

import pandas as pd


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho random, numpy (và các thư viện khác nếu có) để tái lập kết quả."""
    raise NotImplementedError


def timer(func):
    """Decorator đo thời gian chạy của hàm, trả về (kết quả, số giây) hoặc ghi log."""
    raise NotImplementedError


def get_memory_mb() -> float:
    """Trả về dung lượng RAM tiến trình hiện tại (MB), dùng cho benchmark."""
    raise NotImplementedError


def save_result(df: pd.DataFrame, name: str) -> None:
    """Lưu bảng kết quả thực nghiệm ra reports/results/<name>.csv."""
    raise NotImplementedError


def save_fig(fig, name: str) -> None:
    """Lưu hình ra reports/figures/<name>.png (quy ước tên fig_<phần>_<nội dung>)."""
    raise NotImplementedError


def get_logger(name: str):
    """Tạo logger chuẩn (format thời gian, mức INFO) cho từng module."""
    raise NotImplementedError


def ensure_dir(path) -> None:
    """Tạo thư mục nếu chưa tồn tại."""
    raise NotImplementedError
