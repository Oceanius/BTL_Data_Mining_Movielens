"""Tải dữ liệu MovieLens từ GroupLens vào data/raw/<dataset>/.

Chạy:
    python scripts/download_data.py                 # bộ trong config (mặc định ml-1m)
    python scripts/download_data.py ml-latest-small
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data_loader


def main(dataset: str = config.DATASET) -> None:
    target = data_loader.download_movielens(dataset)
    print(f"Dữ liệu {dataset} nằm ở: {target}")
    if dataset != config.DATASET:
        print(f"Lưu ý: config đang dùng {config.DATASET}. Đặt MOVIELENS_DATASET={dataset} để dùng bộ vừa tải.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else config.DATASET)
