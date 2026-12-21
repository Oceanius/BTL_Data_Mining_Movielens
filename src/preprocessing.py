"""Bước 3: Tiền xử lý và chia train/test. Người phụ trách: B (split do A chạy và chia sẻ cho cả nhóm)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    COL_GENRES,
    COL_ITEM,
    COL_RATING,
    COL_TITLE,
    COL_TS,
    COL_USER,
    PROCESSED_DIR,
    SEED,
    TRAIN_RATIO,
    VALID_RATIO,
)


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame thiếu các cột bắt buộc: {', '.join(missing)}")


def _parse_genres(value: object) -> list[str]:
    if not isinstance(value, str) or not value or value == "(no genres listed)":
        return []
    return list(
        dict.fromkeys(
            genre
            for genre in value.split("|")
            if genre and genre != "(no genres listed)"
        )
    )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng trùng, xử lý giá trị thiếu, chuyển timestamp (giây) sang datetime."""
    _require_columns(df, [COL_USER, COL_ITEM, COL_RATING, COL_TS])
    required_data = [COL_USER, COL_ITEM, COL_RATING, COL_TS]
    required_data.extend(
        column for column in (COL_TITLE, COL_GENRES) if column in df.columns
    )

    cleaned = df.drop_duplicates().dropna(subset=required_data).copy()
    if pd.api.types.is_numeric_dtype(cleaned[COL_TS]):
        cleaned[COL_TS] = pd.to_datetime(cleaned[COL_TS], unit="s", errors="coerce")
    else:
        timestamps = pd.to_datetime(cleaned[COL_TS], errors="coerce")
        numeric_timestamps = pd.to_numeric(cleaned[COL_TS], errors="coerce")
        numeric_mask = numeric_timestamps.notna()
        timestamps.loc[numeric_mask] = pd.to_datetime(
            numeric_timestamps.loc[numeric_mask],
            unit="s",
            errors="coerce",
        )
        cleaned[COL_TS] = timestamps

    return cleaned.dropna(subset=[COL_TS]).reset_index(drop=True)


def extract_year(df: pd.DataFrame) -> pd.DataFrame:
    """Dùng regex tách năm phát hành từ title (vd "Toy Story (1995)") thành cột year."""
    _require_columns(df, [COL_TITLE])
    result = df.copy()
    year_strings = (
        result[COL_TITLE]
        .astype("string")
        .str.extract(
            r"\((\d{4})\)\s*$",
            expand=False,
        )
    )
    result["year"] = pd.to_numeric(year_strings, errors="coerce").astype("Int64")
    return result


def split_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Tách cột genres (ngăn cách bởi dấu gạch đứng) thành cột genre_list kiểu list."""
    _require_columns(df, [COL_GENRES])
    result = df.copy()
    result["genre_list"] = result[COL_GENRES].map(_parse_genres)
    return result


def filter_sparse(df: pd.DataFrame, min_user: int, min_movie: int) -> pd.DataFrame:
    """Lọc lặp user/phim quá ít rating cho tới khi cả hai điều kiện cùng thỏa."""
    _require_columns(df, [COL_USER, COL_ITEM])
    if min_user < 0 or min_movie < 0:
        raise ValueError("min_user và min_movie phải lớn hơn hoặc bằng 0")

    filtered = df.copy()
    while not filtered.empty:
        user_counts = filtered[COL_USER].value_counts()
        movie_counts = filtered[COL_ITEM].value_counts()
        keep_users = user_counts[user_counts >= min_user].index
        keep_movies = movie_counts[movie_counts >= min_movie].index
        next_filtered = filtered[
            filtered[COL_USER].isin(keep_users) & filtered[COL_ITEM].isin(keep_movies)
        ]
        if len(next_filtered) == len(filtered):
            break
        filtered = next_filtered

    return filtered.reset_index(drop=True)


def train_test_split_temporal(
    df: pd.DataFrame, ratio: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Với mỗi user, lấy ratio rating cũ nhất vào train, phần mới nhất vào test. Trả về (train, test)."""
    _require_columns(df, [COL_USER, COL_TS])
    if not 0 <= ratio <= 1:
        raise ValueError("ratio phải nằm trong khoảng [0, 1]")
    if df[[COL_USER, COL_TS]].isna().any().any():
        raise ValueError("user_id và timestamp không được thiếu khi chia dữ liệu")

    ordered = df.sort_values([COL_USER, COL_TS], kind="stable").reset_index(drop=True)
    train_parts = []
    test_parts = []
    for _, user_rows in ordered.groupby(COL_USER, sort=False):
        split_at = int(len(user_rows) * ratio)
        train_parts.append(user_rows.iloc[:split_at])
        test_parts.append(user_rows.iloc[split_at:])

    empty = ordered.iloc[0:0].copy()
    train = pd.concat(train_parts, ignore_index=True) if train_parts else empty.copy()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else empty.copy()
    return train, test


def train_test_split_random(
    df: pd.DataFrame, ratio: float = TRAIN_RATIO, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout ngẫu nhiên theo user: mỗi user giữ ngẫu nhiên ratio rating làm train, phần còn lại làm test.

    Số rating train của mỗi user = int(n * ratio), giống chia theo thời gian, chỉ khác là chọn ngẫu nhiên.
    Cùng seed thì cùng kết quả. Đây là phép chia chính (5 seed, xem config.SEEDS).
    """
    _require_columns(df, [COL_USER])
    if not 0 <= ratio <= 1:
        raise ValueError("ratio phải nằm trong khoảng [0, 1]")
    if df[COL_USER].isna().any():
        raise ValueError("user_id không được thiếu khi chia dữ liệu")

    rng = np.random.default_rng(seed)
    shuffled = df.iloc[rng.permutation(len(df))]
    # Sắp lại theo user (stable) để giữ thứ tự ngẫu nhiên bên trong mỗi user
    shuffled = shuffled.sort_values(COL_USER, kind="stable")
    rank = shuffled.groupby(COL_USER, sort=False).cumcount().to_numpy()
    n_train = (shuffled.groupby(COL_USER, sort=False)[COL_USER].transform("size").to_numpy() * ratio).astype(int)
    in_train = rank < n_train
    train = shuffled[in_train].reset_index(drop=True)
    test = shuffled[~in_train].reset_index(drop=True)
    return train, test


def make_split(
    df: pd.DataFrame, split: str = "random", seed: int = SEED, ratio: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia theo tên: "random" (holdout ngẫu nhiên theo user, cần seed) hoặc "temporal" (bỏ qua seed)."""
    if split == "random":
        return train_test_split_random(df, ratio=ratio, seed=seed)
    if split == "temporal":
        return train_test_split_temporal(df, ratio=ratio)
    raise ValueError(f"split={split!r} không hỗ trợ; chọn 'random' hoặc 'temporal'")


def leave_one_out_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mỗi user giữ lại 1 rating mới nhất làm test, phần còn lại là train."""
    _require_columns(df, [COL_USER, COL_TS])
    if df[[COL_USER, COL_TS]].isna().any().any():
        raise ValueError("user_id và timestamp không được thiếu khi chia dữ liệu")

    ordered = df.sort_values([COL_USER, COL_TS], kind="stable").reset_index(drop=True)
    train_parts = []
    test_parts = []
    for _, user_rows in ordered.groupby(COL_USER, sort=False):
        train_parts.append(user_rows.iloc[:-1])
        test_parts.append(user_rows.iloc[-1:])

    empty = ordered.iloc[0:0].copy()
    train = pd.concat(train_parts, ignore_index=True) if train_parts else empty.copy()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else empty.copy()
    return train, test


def train_valid_split(
    train: pd.DataFrame, ratio: float = VALID_RATIO, split: str = "temporal", seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cắt validation từ train theo cùng cách chia với test: (train_sub, valid).

    split="random" dùng holdout ngẫu nhiên theo user với seed; "temporal" lấy phần mới nhất làm validation.
    Dùng để tune tham số mà không chạm vào test. Sau khi chọn được tham số, fit lại trên toàn bộ train.
    """
    return make_split(train, split=split, seed=seed, ratio=ratio)


def load_all_ratings() -> pd.DataFrame:
    """Toàn bộ rating đã làm sạch và lọc (= train + test đã lưu), dùng để chia lại theo từng seed."""
    train, test, _ = load_processed()
    return pd.concat([train, test], ignore_index=True)


def build_id_maps(
    df: pd.DataFrame,
) -> tuple[dict, dict, dict, dict]:
    """Tạo ánh xạ user_id, movie_id sang chỉ số 0..n-1 (và ngược lại) để dựng ma trận."""
    _require_columns(df, [COL_USER, COL_ITEM])
    if df[[COL_USER, COL_ITEM]].isna().any().any():
        raise ValueError("user_id và movie_id không được thiếu khi tạo ánh xạ")

    users = pd.unique(df[COL_USER])
    movies = pd.unique(df[COL_ITEM])
    user_to_index = {user_id: index for index, user_id in enumerate(users)}
    index_to_user = {index: user_id for user_id, index in user_to_index.items()}
    movie_to_index = {movie_id: index for index, movie_id in enumerate(movies)}
    index_to_movie = {index: movie_id for movie_id, index in movie_to_index.items()}
    return user_to_index, index_to_user, movie_to_index, index_to_movie


def save_processed(
    train: pd.DataFrame, test: pd.DataFrame, movies: pd.DataFrame
) -> None:
    """Lưu train/test/movies ra data/processed/*.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    movies.to_parquet(PROCESSED_DIR / "movies.parquet", index=False)


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc lại (train, test, movies) từ data/processed. Mọi thành viên dùng hàm này, không tự chia lại."""
    paths = [
        PROCESSED_DIR / "train.parquet",
        PROCESSED_DIR / "test.parquet",
        PROCESSED_DIR / "movies.parquet",
    ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Thiếu dữ liệu đã xử lý: " + ", ".join(map(str, missing))
        )
    return (
        pd.read_parquet(paths[0]),
        pd.read_parquet(paths[1]),
        pd.read_parquet(paths[2]),
    )
