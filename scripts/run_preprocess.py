"""Chạy preprocessing. Ví dụ: python scripts/run_preprocess.py --raw-dir data/raw/ml-latest-small-official"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data_loader, preprocessing
from src.config import (
    COL_GENRES,
    COL_ITEM,
    COL_TITLE,
    MIN_MOVIE_RATINGS,
    MIN_USER_RATINGS,
    TRAIN_RATIO,
)


def main(raw_dir: Path | None = None) -> None:
    """Gọi load -> clean_data -> extract_year -> split_genres -> filter_sparse -> split -> save_processed."""
    if raw_dir is not None:
        data_loader.RAW_DIR = raw_dir.resolve()
    data_loader.check_raw_files()
    ratings = data_loader.merge_all()
    ratings = preprocessing.clean_data(ratings)
    ratings = preprocessing.extract_year(ratings)
    ratings = preprocessing.split_genres(ratings)
    ratings = preprocessing.filter_sparse(
        ratings,
        min_user=MIN_USER_RATINGS,
        min_movie=MIN_MOVIE_RATINGS,
    )
    train, test = preprocessing.train_test_split_temporal(
        ratings,
        ratio=TRAIN_RATIO,
    )
    movies = ratings[
        [COL_ITEM, COL_TITLE, COL_GENRES, "year", "genre_list"]
    ].drop_duplicates(COL_ITEM)
    preprocessing.save_processed(train, test, movies)
    print(
        f"Preprocessing complete: {len(train)} train rows, "
        f"{len(test)} test rows, {len(movies)} movies."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MovieLens preprocessing.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Raw dataset directory (defaults to config.RAW_DIR).",
    )
    main(parser.parse_args().raw_dir)
