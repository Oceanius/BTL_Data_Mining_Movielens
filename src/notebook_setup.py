"""Thiết lập môi trường cho các notebook, dùng chung trên Kaggle và máy cục bộ. Người phụ trách: A.

Cell đầu của mỗi notebook đặt biến môi trường, clone mã nguồn khi chạy trên Kaggle, rồi gọi:

    from src.notebook_setup import prepare
    prepare(["preprocess", "mining"])

prepare() thực hiện lần lượt:
    1. Kiểm tra gói phụ thuộc. Trên Kaggle cài mlxtend với --no-deps để giữ nguyên numpy/scipy của image.
    2. Bảo đảm có dữ liệu thô trong config.RAW_DIR: dùng Kaggle Dataset nếu được gắn vào notebook,
       nếu không thì tải từ GroupLens.
    3. Chạy các script trong scripts/ cho những bước được yêu cầu (kèm bước tiền đề) mà chưa có kết quả.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from src import config

IS_KAGGLE = Path("/kaggle/working").exists()
KAGGLE_INPUT = Path("/kaggle/input")
REQUIRED_PACKAGES = ("mlxtend",)

# Bước -> (script, file kết quả đánh dấu bước đã hoàn thành)
STEPS = {
    "preprocess": ("run_preprocess.py", lambda: config.PROCESSED_DIR / "train.parquet"),
    "eda": ("run_eda.py", lambda: config.FIGURES_DIR / "fig_eda_rating_hist.png"),
    "mining": ("run_mining.py", lambda: config.RESULTS_DIR / "mining_scaling.csv"),
    "rules": ("run_rules.py", lambda: config.RESULTS_DIR / "rules_filtered.csv"),
    "eval": ("run_eval.py", lambda: config.RESULTS_DIR / "model_comparison.csv"),
}
# Bước tiền đề của từng bước
DEPENDS = {"preprocess": [], "eda": [], "mining": ["preprocess"], "rules": ["preprocess"], "eval": ["preprocess"]}


def run_script(script: str, *args: str) -> None:
    """Chạy scripts/<script> trong tiến trình con và chuyển tiếp log ra output của cell."""
    cmd = [sys.executable, "-u", str(config.ROOT_DIR / "scripts" / script), *args]
    print("$", " ".join([script, *args]), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(cmd, cwd=config.ROOT_DIR, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{script} kết thúc với mã lỗi {proc.returncode}")


def ensure_packages() -> None:
    """Cài gói còn thiếu trên Kaggle; trên máy cục bộ chỉ báo lỗi kèm lệnh cài."""
    missing = [p for p in REQUIRED_PACKAGES if importlib.util.find_spec(p) is None]
    if not missing:
        return
    if not IS_KAGGLE:
        raise ImportError(f"Thiếu gói {missing}. Cài bằng: pip install {' '.join(missing)}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *missing], check=True)


def _find_kaggle_raw() -> Path | None:
    """Tìm thư mục dữ liệu thô của bộ đang dùng trong /kaggle/input (khi gắn Kaggle Dataset)."""
    if not KAGGLE_INPUT.is_dir():
        return None
    ratings, movies = ("ratings.dat", "movies.dat") if config.DATASET == "ml-1m" else ("ratings.csv", "movies.csv")
    for path in sorted(KAGGLE_INPUT.rglob(ratings)):
        folder = path.parent
        # ml-latest-small và ml-latest dùng cùng tên file nên yêu cầu tên thư mục khớp
        if (folder / movies).is_file() and (config.DATASET == "ml-1m" or config.DATASET in str(folder)):
            return folder
    return None


def ensure_raw_data() -> Path:
    """Bảo đảm config.RAW_DIR có dữ liệu thô; trả về thư mục đó."""
    raw = config.RAW_DIR
    if (raw / "ratings.dat").is_file() or (raw / "ratings.csv").is_file():
        return raw
    found = _find_kaggle_raw()
    if found is not None:
        raw.parent.mkdir(parents=True, exist_ok=True)
        if raw.is_symlink():
            raw.unlink()
        elif raw.exists():
            raw.rmdir()
        raw.symlink_to(found, target_is_directory=True)
        return raw
    from src import data_loader
    return data_loader.download_movielens(config.DATASET)


def _order(steps: list[str]) -> list[str]:
    """Sắp các bước theo thứ tự chạy, bổ sung bước tiền đề, không lặp."""
    ordered: list[str] = []

    def add(step: str) -> None:
        if step not in STEPS:
            raise ValueError(f"Bước {step!r} không hợp lệ; chọn trong {list(STEPS)}")
        for dep in DEPENDS[step]:
            add(dep)
        if step not in ordered:
            ordered.append(step)

    for step in steps:
        add(step)
    return ordered


def prepare(steps: list[str] | tuple = ("preprocess",), force: bool = False,
            eval_args: list[str] | None = None, mining_args: list[str] | None = None) -> None:
    """Chuẩn bị gói, dữ liệu thô và kết quả của các bước notebook cần.

    steps: các bước trong STEPS; bước tiền đề được thêm tự động.
    force: chạy lại các bước được yêu cầu kể cả khi đã có kết quả (bước tiền đề vẫn được bỏ qua nếu đã có).
    eval_args: tham số bổ sung cho run_eval.py, ví dụ ["--quick"].
    mining_args: tham số bổ sung cho run_mining.py, ví dụ ["--reuse-benchmark"].
    """
    ensure_packages()
    raw = ensure_raw_data()
    print(f"Bộ dữ liệu: {config.DATASET} | dữ liệu thô: {raw} | kết quả: {config.REPORTS_DIR}")
    extra = {"eval": eval_args or [], "mining": mining_args or []}
    for step in _order(list(steps)):
        script, done = STEPS[step]
        if done().is_file() and not (force and step in steps):
            print(f"[{step}] đã có kết quả ({done().name}), bỏ qua")
            continue
        run_script(script, *extra.get(step, []))
