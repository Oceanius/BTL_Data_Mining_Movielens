"""Bước 1: Đọc dữ liệu MovieLens. Người phụ trách: B.

Hỗ trợ hai định dạng, tự nhận theo file có trong RAW_DIR:
    - ml-latest-small: ratings.csv, movies.csv, tags.csv, links.csv (có header, phân tách bằng dấu phẩy)
    - ml-1m          : ratings.dat, movies.dat, users.dat (không header, phân tách bằng "::", mã hóa latin-1)
Mọi hàm đều trả về cùng tên cột chuẩn (user_id, movie_id, rating, timestamp, title, genres),
nên phần còn lại của dự án không cần biết đang dùng bộ nào.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config
from .config import RAW_DIR

# Cột của các file .dat trong ml-1m (theo README của GroupLens)
_DAT_COLUMNS = {
    "ratings.dat": ["user_id", "movie_id", "rating", "timestamp"],
    "movies.dat": ["movie_id", "title", "genres"],
    "users.dat": ["user_id", "gender", "age", "occupation", "zip_code"],
}


def _raw_format() -> str:
    """Trả về "dat" (ml-1m) hoặc "csv" (ml-latest-small) tùy file có trong RAW_DIR."""
    if (RAW_DIR / "ratings.dat").is_file():
        return "dat"
    return "csv"


def _read_dat(filename: str) -> pd.DataFrame:
    """Đọc một file .dat của ml-1m: phân tách "::", không header, mã hóa latin-1."""
    path = RAW_DIR / filename
    # Đọc cả file rồi đổi "::" thành tab: nhanh hơn nhiều so với sep="::" (engine python) với 1 triệu dòng.
    # Tiêu đề phim không chứa tab nên cách này an toàn.
    text = path.read_text(encoding="latin-1").replace("::", "\t")
    return pd.read_csv(io.StringIO(text), sep="\t", header=None, names=_DAT_COLUMNS[filename],
                       quoting=3)  # quoting=3 (QUOTE_NONE): tiêu đề có dấu " không bị hiểu sai


def _check_columns(df: pd.DataFrame, required: list[str], filename: str) -> pd.DataFrame:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{filename} thiếu các cột: {', '.join(missing)}")
    return df[required]


def load_ratings() -> pd.DataFrame:
    """Đọc rating, trả về cột user_id, movie_id, rating, timestamp (timestamp tính bằng giây)."""
    required = ["user_id", "movie_id", "rating", "timestamp"]
    if _raw_format() == "dat":
        ratings = _read_dat("ratings.dat")
        ratings["rating"] = ratings["rating"].astype(float)
        return _check_columns(ratings, required, "ratings.dat")

    ratings = pd.read_csv(RAW_DIR / "ratings.csv").rename(columns={
        "userId": "user_id",
        "movieId": "movie_id",
    })
    return _check_columns(ratings, required, "ratings.csv")


def load_movies() -> pd.DataFrame:
    """Đọc danh sách phim, trả về cột movie_id, title, genres."""
    required = ["movie_id", "title", "genres"]
    if _raw_format() == "dat":
        movies = _read_dat("movies.dat")
        # ml-1m viết "Children's", ml-latest-small viết "Children": thống nhất để so sánh được
        movies["genres"] = movies["genres"].str.replace("Children's", "Children", regex=False)
        return _check_columns(movies, required, "movies.dat")

    movies = pd.read_csv(RAW_DIR / "movies.csv").rename(columns={"movieId": "movie_id"})
    return _check_columns(movies, required, "movies.csv")


def load_users() -> pd.DataFrame:
    """(Chỉ ml-1m) Đọc users.dat: user_id, gender, age, occupation, zip_code."""
    if _raw_format() != "dat":
        raise FileNotFoundError("Bộ dữ liệu hiện tại không có thông tin người dùng (chỉ ml-1m có users.dat).")
    return _read_dat("users.dat")


def load_tags() -> pd.DataFrame:
    """(Chỉ ml-latest-small) Đọc tags.csv, dùng cho phân tích mở rộng."""
    tags = pd.read_csv(RAW_DIR / "tags.csv").rename(columns={
        "userId": "user_id",
        "movieId": "movie_id",
    })
    return _check_columns(tags, ["user_id", "movie_id", "tag", "timestamp"], "tags.csv")


def load_links() -> pd.DataFrame:
    """(Chỉ ml-latest-small) Đọc links.csv (imdbId, tmdbId) để lấy poster khi làm demo."""
    links = pd.read_csv(RAW_DIR / "links.csv").rename(columns={
        "movieId": "movie_id",
        "imdbId": "imdb_id",
        "tmdbId": "tmdb_id",
    })
    return _check_columns(links, ["movie_id", "imdb_id", "tmdb_id"], "links.csv")


def merge_all() -> pd.DataFrame:
    """Gộp ratings với movies theo movie_id, trả về DataFrame đầy đủ cột chuẩn."""
    merged = load_ratings().merge(load_movies(), on="movie_id", how="left")
    return merged[["user_id", "movie_id", "rating", "timestamp", "title", "genres"]]


def check_raw_files() -> bool:
    """Kiểm tra các file dữ liệu thô có tồn tại trong RAW_DIR, báo lỗi rõ ràng nếu thiếu."""
    required = (["ratings.dat", "movies.dat"] if _raw_format() == "dat"
                else ["ratings.csv", "movies.csv"])
    missing = [name for name in required if not (RAW_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu dữ liệu thô: {', '.join(str(RAW_DIR / n) for n in missing)}. "
            f"Chạy: python scripts/download_data.py (bộ hiện tại: {config.DATASET})"
        )
    return True


def download_movielens(dataset: str = config.DATASET, raw_root: Path | None = None) -> Path:
    """Tải file zip của GroupLens và giải nén vào data/raw/<dataset>/. Bỏ qua nếu đã có.

    Trả về thư mục chứa dữ liệu thô. Dùng được cả trên máy cá nhân và Kaggle (cần bật Internet).
    """
    if dataset not in config.SUPPORTED_DATASETS:
        raise ValueError(f"Không hỗ trợ bộ {dataset!r}")
    raw_root = Path(raw_root) if raw_root is not None else config.DATA_DIR / "raw"
    target = raw_root / dataset
    if (target / "ratings.dat").is_file() or (target / "ratings.csv").is_file():
        return target

    raw_root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(config.SUPPORTED_DATASETS[dataset], timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        root = raw_root.resolve()
        for member in zf.namelist():
            # Chặn đường dẫn kiểu "../" trong file zip (zip slip)
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"Đường dẫn không hợp lệ trong file zip: {member}")
        zf.extractall(raw_root)   # zip của GroupLens chứa sẵn thư mục <dataset>/
    return target
