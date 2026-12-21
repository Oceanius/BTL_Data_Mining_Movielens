from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src import config, preprocessing


@pytest.fixture
def ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            config.COL_USER: [1, 1, 1, 2, 2, 2],
            config.COL_ITEM: [10, 20, 30, 10, 20, 30],
            config.COL_RATING: [5.0, 4.0, 3.0, 4.0, 2.0, 5.0],
            config.COL_TS: [
                1577836800,
                1580515200,
                1583020800,
                1577836800,
                1580515200,
                1583020800,
            ],
            config.COL_TITLE: [
                "Movie A (2000)",
                "Movie B (2001)",
                "Untitled",
                "Movie A (2000)",
                "Movie B (2001)",
                "Untitled",
            ],
            config.COL_GENRES: [
                "Action|Comedy",
                "Drama",
                "(no genres listed)",
                "Action|Comedy",
                "Drama",
                None,
            ],
        }
    )


def test_clean_data_deduplicates_drops_missing_and_converts_timestamp() -> None:
    raw = pd.DataFrame(
        {
            config.COL_USER: [1, 1, 2, 3],
            config.COL_ITEM: [10, 10, 20, 30],
            config.COL_RATING: [5.0, 5.0, None, 2.0],
            config.COL_TS: [1577836800, 1577836800, 1580515200, "invalid"],
            config.COL_TITLE: ["Movie (2000)", "Movie (2000)", "Other (2001)", "Bad"],
            config.COL_GENRES: ["Action", "Action", "Drama", "Drama"],
        }
    )

    cleaned = preprocessing.clean_data(raw)

    assert len(cleaned) == 1
    assert cleaned.loc[0, config.COL_TS] == pd.Timestamp("2020-01-01")


def test_extract_year_and_split_genres(ratings: pd.DataFrame) -> None:
    prepared = preprocessing.split_genres(preprocessing.extract_year(ratings))

    assert prepared["year"].iloc[:2].tolist() == [2000, 2001]
    assert pd.isna(prepared["year"].iloc[2])
    assert prepared["genre_list"].iloc[0] == ["Action", "Comedy"]
    assert prepared["genre_list"].iloc[2] == []
    assert prepared["genre_list"].iloc[5] == []


def test_split_no_temporal_leakage(ratings: pd.DataFrame) -> None:
    train, test = preprocessing.train_test_split_temporal(ratings, ratio=0.67)

    assert len(train) == 4
    assert len(test) == 2
    latest_train = train.groupby(config.COL_USER)[config.COL_TS].max()
    earliest_test = test.groupby(config.COL_USER)[config.COL_TS].min()
    assert (earliest_test >= latest_train).all()


def test_leave_one_out_keeps_latest_rating_for_each_user(ratings: pd.DataFrame) -> None:
    train, test = preprocessing.leave_one_out_split(ratings)

    assert len(test) == ratings[config.COL_USER].nunique()
    assert test.groupby(config.COL_USER)[config.COL_TS].first().eq(1583020800).all()
    assert len(train) + len(test) == len(ratings)


def test_filter_sparse_repeats_until_both_thresholds_hold() -> None:
    sparse = pd.DataFrame(
        {
            config.COL_USER: [1, 1, 1, 2, 2],
            config.COL_ITEM: [10, 10, 20, 20, 30],
        }
    )

    filtered = preprocessing.filter_sparse(sparse, min_user=2, min_movie=2)

    assert set(filtered[config.COL_USER]) == {1}
    assert set(filtered[config.COL_ITEM]) == {10}
    assert filtered[config.COL_USER].value_counts().min() >= 2
    assert filtered[config.COL_ITEM].value_counts().min() >= 2


def test_build_id_maps_round_trips_identifiers(ratings: pd.DataFrame) -> None:
    user_to_index, index_to_user, movie_to_index, index_to_movie = (
        preprocessing.build_id_maps(ratings)
    )

    assert user_to_index == {1: 0, 2: 1}
    assert index_to_user == {0: 1, 1: 2}
    assert movie_to_index == {10: 0, 20: 1, 30: 2}
    assert index_to_movie == {0: 10, 1: 20, 2: 30}


def test_save_and_load_processed(
    ratings: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, test = preprocessing.train_test_split_temporal(ratings)
    movies = ratings[[config.COL_ITEM, config.COL_TITLE]].drop_duplicates()
    monkeypatch.setattr(preprocessing, "PROCESSED_DIR", tmp_path)

    preprocessing.save_processed(train, test, movies)
    loaded_train, loaded_test, loaded_movies = preprocessing.load_processed()

    pd.testing.assert_frame_equal(train, loaded_train)
    pd.testing.assert_frame_equal(test, loaded_test)
    pd.testing.assert_frame_equal(movies, loaded_movies)


def test_rejects_invalid_split_ratio(ratings: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="ratio"):
        preprocessing.train_test_split_temporal(ratings, ratio=1.1)


def test_train_valid_split_temporal_no_overlap():
    """Validation lấy phần mới nhất của train mỗi user, không trùng dòng với phần còn lại."""
    from src.preprocessing import train_valid_split

    df = pd.DataFrame({
        "user_id": [1] * 5 + [2] * 5,
        "movie_id": list(range(10)),
        "rating": [4.0] * 10,
        "timestamp": list(range(10)),
    })
    sub, valid = train_valid_split(df, ratio=0.8)
    assert len(sub) == 8 and len(valid) == 2
    assert set(valid["movie_id"]) == {4, 9}          # rating mới nhất của từng user
    for u in (1, 2):
        assert sub[sub.user_id == u].timestamp.max() < valid[valid.user_id == u].timestamp.min()


def _many_ratings() -> pd.DataFrame:
    rows = [(u, m, 4.0, m) for u in range(1, 6) for m in range(u * 7)]   # user u có 7u rating
    return pd.DataFrame(rows, columns=[config.COL_USER, config.COL_ITEM, config.COL_RATING, config.COL_TS])


def test_train_test_split_random_per_user_counts_and_partition():
    """Mỗi user giữ đúng int(n * ratio) rating trong train; train và test chia hết dữ liệu, không trùng."""
    df = _many_ratings()
    train, test = preprocessing.train_test_split_random(df, ratio=0.8, seed=1)
    assert len(train) + len(test) == len(df)
    key = [config.COL_USER, config.COL_ITEM]
    assert train.merge(test, on=key).empty
    pd.testing.assert_frame_equal(
        pd.concat([train, test]).sort_values(key).reset_index(drop=True)[key],
        df.sort_values(key).reset_index(drop=True)[key],
    )
    sizes = df.groupby(config.COL_USER).size()
    assert train.groupby(config.COL_USER).size().to_dict() == (sizes * 0.8).astype(int).to_dict()


def test_train_test_split_random_reproducible_and_seed_dependent():
    df = _many_ratings()
    a, _ = preprocessing.train_test_split_random(df, seed=7)
    b, _ = preprocessing.train_test_split_random(df, seed=7)
    c, _ = preprocessing.train_test_split_random(df, seed=8)
    key = [config.COL_USER, config.COL_ITEM]
    as_set = lambda d: set(map(tuple, d[key].to_numpy()))
    assert as_set(a) == as_set(b)
    assert as_set(a) != as_set(c)
    # Khác chia theo thời gian
    t, _ = preprocessing.train_test_split_temporal(df)
    assert as_set(a) != as_set(t)


def test_make_split_and_random_valid_split():
    df = _many_ratings()
    tr, te = preprocessing.make_split(df, split="temporal")
    tr2, te2 = preprocessing.train_test_split_temporal(df)
    pd.testing.assert_frame_equal(tr, tr2)
    with pytest.raises(ValueError):
        preprocessing.make_split(df, split="bogus")
    sub, valid = preprocessing.train_valid_split(tr, split="random", seed=3)
    assert len(sub) + len(valid) == len(tr)
