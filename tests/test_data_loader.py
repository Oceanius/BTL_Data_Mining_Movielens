"""Test đọc dữ liệu cho cả hai định dạng: ml-1m (.dat) và ml-latest-small (.csv). Người phụ trách: B."""
from __future__ import annotations

import pandas as pd
import pytest

from src import data_loader


def _write_ml1m(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ratings.dat").write_text("1::10::5::978300760\n1::20::3::978302109\n2::10::4::978301968\n",
                                        encoding="latin-1")
    # Tiêu đề có dấu phẩy, dấu nháy và ký tự latin-1 (é) như trong ml-1m thật
    (folder / "movies.dat").write_text(
        '10::Toy Story (1995)::Animation|Children\'s|Comedy\n'
        '20::"Cité des enfants perdus, La (1995)"::Adventure|Sci-Fi\n',
        encoding="latin-1")
    (folder / "users.dat").write_text("1::F::1::10::48067\n2::M::56::16::70072\n", encoding="latin-1")


def _write_small(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"userId": [1, 2], "movieId": [10, 10], "rating": [4.5, 3.0],
                  "timestamp": [964982703, 964981247]}).to_csv(folder / "ratings.csv", index=False)
    pd.DataFrame({"movieId": [10], "title": ["Toy Story (1995)"],
                  "genres": ["Animation|Children|Comedy"]}).to_csv(folder / "movies.csv", index=False)


def test_load_ml1m_dat(tmp_path, monkeypatch):
    raw = tmp_path / "ml-1m"
    _write_ml1m(raw)
    monkeypatch.setattr(data_loader, "RAW_DIR", raw)

    assert data_loader.check_raw_files()
    ratings = data_loader.load_ratings()
    assert list(ratings.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert len(ratings) == 3 and ratings["rating"].dtype == float

    movies = data_loader.load_movies()
    assert movies.loc[movies["movie_id"] == 10, "genres"].item() == "Animation|Children|Comedy"
    assert "Cité" in movies.loc[movies["movie_id"] == 20, "title"].item()

    merged = data_loader.merge_all()
    assert list(merged.columns) == ["user_id", "movie_id", "rating", "timestamp", "title", "genres"]
    assert merged["title"].notna().all()

    users = data_loader.load_users()
    assert list(users.columns) == ["user_id", "gender", "age", "occupation", "zip_code"]


def test_load_ml_latest_small_csv(tmp_path, monkeypatch):
    raw = tmp_path / "ml-latest-small"
    _write_small(raw)
    monkeypatch.setattr(data_loader, "RAW_DIR", raw)

    merged = data_loader.merge_all()
    assert list(merged.columns) == ["user_id", "movie_id", "rating", "timestamp", "title", "genres"]
    assert len(merged) == 2
    with pytest.raises(FileNotFoundError):
        data_loader.load_users()       # bộ csv không có users.dat


def test_check_raw_files_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="download_data"):
        data_loader.check_raw_files()
