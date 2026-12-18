"""Test cho mining.py (pytest). Người phụ trách: C."""
from __future__ import annotations

import pandas as pd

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
