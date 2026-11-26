"""Test chung cho mọi recommender (pytest). Người phụ trách: E."""
from __future__ import annotations



def test_recommend_returns_k_items():
    """Mọi model trả đúng k phim."""
    raise NotImplementedError


def test_no_seen_items():
    """Gợi ý không chứa phim user đã xem khi exclude_seen=True."""
    raise NotImplementedError


def test_assoc_fallback_when_no_rule():
    """User không khớp luật nào vẫn nhận gợi ý từ fallback."""
    raise NotImplementedError


def test_unknown_user():
    """User chưa từng thấy không làm model lỗi (trả về top phổ biến)."""
    raise NotImplementedError
