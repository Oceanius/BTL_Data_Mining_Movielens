"""Hàm tiện ích dùng chung toàn dự án. Người phụ trách: A."""
from __future__ import annotations

import functools
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, SEED


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho random, numpy (và PYTHONHASHSEED) để tái lập kết quả."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def timer(func):
    """Decorator đo thời gian chạy của hàm, trả về (kết quả, số giây)."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        return result, elapsed

    return wrapper


def get_memory_mb() -> float:
    """Trả về dung lượng RAM tiến trình hiện tại (MB), dùng cho benchmark."""
    import psutil

    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def ensure_dir(path) -> Path:
    """Tạo thư mục nếu chưa tồn tại và trả về Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_result(df: pd.DataFrame, name: str) -> Path:
    """Lưu bảng kết quả thực nghiệm ra reports/results/<name>.csv."""
    ensure_dir(RESULTS_DIR)
    filename = name if name.endswith(".csv") else f"{name}.csv"
    out_path = RESULTS_DIR / filename
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def save_fig(fig, name: str) -> Path:
    """Lưu hình ra reports/figures/<name>.png (quy ước tên fig_<phần>_<nội dung>)."""
    ensure_dir(FIGURES_DIR)
    filename = name if name.endswith(".png") else f"{name}.png"
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return out_path


def get_logger(name: str) -> logging.Logger:
    """Tạo logger chuẩn (format thời gian, mức INFO) cho từng module."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger
