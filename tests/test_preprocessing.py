"""Test cho preprocessing.py (pytest). Người phụ trách: B."""
from __future__ import annotations



def test_extract_year():
    """Tách đúng năm từ tiêu đề, xử lý tiêu đề không có năm."""
    raise NotImplementedError


def test_split_no_leakage():
    """Mọi timestamp test của user >= timestamp train của user đó."""
    raise NotImplementedError


def test_filter_sparse_stable():
    """Sau lọc, mọi user/phim đều đạt ngưỡng tối thiểu."""
    raise NotImplementedError
