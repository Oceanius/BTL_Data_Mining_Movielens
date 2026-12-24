"""Test cho notebook_setup.py (pytest). Người phụ trách: A."""
from __future__ import annotations

import pytest

from src import config, notebook_setup as ns


def test_order_adds_dependencies_once():
    assert ns._order(["eval"]) == ["preprocess", "eval"]
    assert ns._order(["mining", "rules", "eval"]) == ["preprocess", "mining", "rules", "eval"]
    with pytest.raises(ValueError):
        ns._order(["bogus"])


def test_ensure_raw_data_uses_existing_raw(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / config.DATASET
    raw.mkdir(parents=True)
    (raw / "ratings.dat").write_text("")
    monkeypatch.setattr(config, "RAW_DIR", raw)
    assert ns.ensure_raw_data() == raw


def test_find_kaggle_raw_and_link(tmp_path, monkeypatch):
    """Dữ liệu gắn trong /kaggle/input được liên kết vào RAW_DIR thay vì tải lại."""
    monkeypatch.setattr(config, "DATASET", "ml-1m")
    found = tmp_path / "input" / "movielens-1m" / "ml-1m"
    found.mkdir(parents=True)
    for name in ("ratings.dat", "movies.dat"):
        (found / name).write_text("")
    raw = tmp_path / "data" / "raw" / "ml-1m"
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(ns, "KAGGLE_INPUT", tmp_path / "input")
    assert ns._find_kaggle_raw() == found
    try:
        result = ns.ensure_raw_data()
    except OSError:
        pytest.skip("hệ điều hành không cho tạo symlink")
    assert (result / "ratings.dat").is_file()


def test_prepare_skips_finished_steps(tmp_path, monkeypatch, capsys):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    (raw / "ratings.dat").write_text("")
    (processed / "train.parquet").write_text("")
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(ns, "ensure_packages", lambda: None)
    calls = []
    monkeypatch.setattr(ns, "run_script", lambda script, *a: calls.append((script, a)))
    ns.prepare(["eval"], eval_args=["--quick"])
    assert calls == [("run_eval.py", ("--quick",))]
    assert "bỏ qua" in capsys.readouterr().out
    ns.prepare(["mining"], mining_args=["--reuse-benchmark"])
    assert calls[-1] == ("run_mining.py", ("--reuse-benchmark",))
