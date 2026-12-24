"""Test cho mining.py (pytest). Người phụ trách: C."""
from __future__ import annotations

import pandas as pd
import pytest

from src.fpgrowth_scratch import fpgrowth_scratch
from src.mining import (
    check_same_result,
    run_apriori,
    run_eclat,
    run_fpgrowth,
)
from src.transactions import to_onehot


def _sample_transactions() -> list:
    return [
        ["A", "B", "C"],
        ["A", "B", "D"],
        ["A", "C", "D"],
        ["B", "C", "D"],
        ["A", "B", "C", "D"],
        ["A", "B"],
    ]


def test_apriori_equals_fpgrowth():
    """Hai thuật toán trả cùng itemsets và support trên dữ liệu nhỏ."""
    tx = _sample_transactions()
    onehot = to_onehot(tx)
    res_ap = run_apriori(onehot, min_support=0.5)
    res_fp = run_fpgrowth(onehot, min_support=0.5)
    assert not res_ap.empty
    assert check_same_result(res_ap, res_fp)


def test_eclat_equals_fpgrowth():
    """Eclat tự cài khớp kết quả mlxtend."""
    tx = _sample_transactions()
    onehot = to_onehot(tx)
    res_fp = run_fpgrowth(onehot, min_support=0.5)
    res_ec = run_eclat(tx, min_support=0.5)
    assert check_same_result(res_fp, res_ec)


def test_scratch_fpgrowth_matches():
    """FP-Growth tự cài khớp mlxtend."""
    tx = _sample_transactions()
    onehot = to_onehot(tx)
    res_fp = run_fpgrowth(onehot, min_support=0.5)

    scratch_dict = fpgrowth_scratch(tx, min_support=0.5)
    res_scratch = pd.DataFrame(
        [{"support": sup, "itemsets": itemset} for itemset, sup in scratch_dict.items()]
    )
    assert check_same_result(res_fp, res_scratch)


def test_support_threshold_respected():
    """Mọi itemset có support >= min_support."""
    tx = _sample_transactions()
    onehot = to_onehot(tx)
    min_sup = 0.5
    for res in (
        run_apriori(onehot, min_support=min_sup),
        run_fpgrowth(onehot, min_support=min_sup),
        run_eclat(tx, min_support=min_sup),
    ):
        assert (res["support"] >= min_sup - 1e-12).all()


@pytest.mark.parametrize("max_len", [1, 2, 3, 4, None])
def test_projected_fpgrowth_matches_mlxtend(max_len):
    """FP-Growth dạng chiếu cho cùng tập itemset và support với mlxtend ở mọi max_len."""
    import numpy as np
    from src.mining import check_same_result, run_fpgrowth, run_fpgrowth_projected
    from src.transactions import to_onehot

    rng = np.random.default_rng(3)
    p = np.linspace(0.7, 0.1, 12)
    tx = [np.flatnonzero(rng.random(12) < p).tolist() or [0] for _ in range(80)]
    a = run_fpgrowth(to_onehot(tx), 0.1, max_len)
    b = run_fpgrowth_projected(tx, 0.1, max_len)
    assert len(a) == len(b) > 0
    assert check_same_result(a, b)


def test_benchmark_scaling(monkeypatch):
    """Đủ dòng cho mỗi (tỉ lệ, thuật toán), số giao dịch tăng dần, các thuật toán cho cùng số itemset."""
    from src import mining

    saved = {}
    monkeypatch.setattr(mining, "save_result", lambda df, name: saved.update({name: df}))
    algos = ["apriori", "fpgrowth", "eclat", "fpgrowth_scratch"]
    out = mining.benchmark_scaling(_sample_transactions(), algos, [0.5, 1.0], 0.5, repeats=2)
    assert out["num_transactions"].tolist() == [3] * 4 + [6] * 4
    assert (out.groupby("num_transactions")["num_itemsets"].nunique() == 1).all()
    assert (out["time_sec"] > 0).all()
    assert saved["mining_scaling"] is out


def test_benchmark_scaling_rejects_bad_fraction():
    from src.mining import benchmark_scaling

    with pytest.raises(ValueError):
        benchmark_scaling(_sample_transactions(), ["eclat"], [1.5], 0.5)


def test_load_saved_benchmark_checks_data(tmp_path):
    """Chỉ dùng lại benchmark khi lưới min_support và số itemset khớp với dữ liệu hiện tại."""
    from scripts import run_mining as rm

    path = tmp_path / "bench.csv"
    assert rm.load_saved_benchmark(10, path) is None
    grid = rm.MIN_SUPPORT_GRID
    df = pd.DataFrame({"algorithm": "eclat", "min_support": grid, "num_itemsets": 10})
    df.to_csv(path, index=False)
    assert len(rm.load_saved_benchmark(10, path)) == len(grid)
    assert rm.load_saved_benchmark(11, path) is None
    df.iloc[1:].to_csv(path, index=False)
    assert rm.load_saved_benchmark(10, path) is None
