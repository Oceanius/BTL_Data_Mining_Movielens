"""Chạy bước 7-8: huấn luyện mọi model và đánh giá. Chạy: python scripts/run_eval.py"""
from __future__ import annotations



def build_models() -> list:
    """Khởi tạo danh sách model (Popularity, AssocRule, ItemCF, UserCF, SVD, Hybrid) với tham số từ config."""
    raise NotImplementedError


def main():
    """fit từng model, compare_models, evaluate_by_user_group, lưu kết quả và hình."""
    raise NotImplementedError
if __name__ == "__main__":
    main()
