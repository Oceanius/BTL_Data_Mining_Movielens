"""Test cho mining.py (pytest). Người phụ trách: C."""
from __future__ import annotations



def test_apriori_equals_fpgrowth():
    """Hai thuật toán trả cùng itemsets và support trên dữ liệu nhỏ."""
    raise NotImplementedError


def test_eclat_equals_fpgrowth():
    """Eclat tự cài khớp kết quả mlxtend."""
    raise NotImplementedError


def test_scratch_fpgrowth_matches():
    """FP-Growth tự cài khớp mlxtend."""
    raise NotImplementedError


def test_support_threshold_respected():
    """Mọi itemset có support >= min_support."""
    raise NotImplementedError
