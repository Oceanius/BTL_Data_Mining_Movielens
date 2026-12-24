"""Cấu hình tập trung. KHÔNG hard-code tham số ở nơi khác, hãy import từ đây. Người phụ trách: A."""
import os
from pathlib import Path

# --- Bộ dữ liệu ---
# Đổi bộ dữ liệu bằng biến môi trường MOVIELENS_DATASET (không cần sửa code):
#   "ml-1m"           : 6.040 user, ~3.700 phim, 1 triệu rating, có users.dat (giới tính/tuổi/nghề)
#   "ml-latest-small" : 610 user, ~9.700 phim, ~100 nghìn rating (bộ nhóm dùng ban đầu)
SUPPORTED_DATASETS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
}
DATASET = os.environ.get("MOVIELENS_DATASET", "ml-1m")
if DATASET not in SUPPORTED_DATASETS:
    raise ValueError(f"MOVIELENS_DATASET={DATASET!r} không hỗ trợ; chọn một trong {list(SUPPORTED_DATASETS)}")

# --- Môi trường & Hugging Face ---
IS_KAGGLE = Path("/kaggle/working").exists()
HF_REPO_ID = "Ares628/Movielens_datamining"
HF_REPO_TYPE = "dataset"
HF_RAW_SUBDIR = f"raw/{DATASET}"
HF_PROCESSED_SUBDIR = f"processed/{DATASET}"

# --- Đường dẫn ---
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MOVIELENS_DATA_DIR", str(ROOT_DIR / "data")))
RAW_DIR = DATA_DIR / "raw" / DATASET
PROCESSED_DIR = DATA_DIR / "processed" / DATASET   # tách theo bộ dữ liệu để không ghi đè lẫn nhau
# Đổi nơi lưu kết quả bằng MOVIELENS_REPORTS_DIR (vd trên Kaggle: /kaggle/working/reports)
REPORTS_DIR = Path(os.environ.get("MOVIELENS_REPORTS_DIR", str(ROOT_DIR / "reports")))
RESULTS_DIR = REPORTS_DIR / "results"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Chung ---
SEED = 42
TOP_K = 10
TOP_K_LIST = [5, 10, 20]

# --- Quy ước tên cột ---
COL_USER, COL_ITEM, COL_RATING, COL_TS = "user_id", "movie_id", "rating", "timestamp"
COL_TITLE, COL_GENRES = "title", "genres"

# --- Tiền xử lý ---
MIN_USER_RATINGS = 20      # lọc user có ít hơn ngần này rating
MIN_MOVIE_RATINGS = 10     # lọc phim có ít hơn ngần này rating
TRAIN_RATIO = 0.8
VALID_RATIO = 0.8          # trong train: 80% để fit khi tune, 20% làm validation (chia cùng kiểu với test)

# --- Giao thức đánh giá (PLAN.md mục 4) ---
# Chia chính: holdout ngẫu nhiên 20% rating của mỗi user, lặp lại với 5 seed, báo mean ± std.
# Kiểm tra độ vững: thêm một lượt chia theo thời gian (20% rating mới nhất của mỗi user làm test).
SEEDS = [42, 43, 44, 45, 46]
MAIN_SPLIT = "random"
ROBUSTNESS_SPLIT = "temporal"
RELEVANT_THRESHOLD = 4.0   # rating >= ngưỡng này coi là "thích"

# --- Khai phá ---
TOP_N_ITEMS = 500                       # chỉ giữ N phim phổ biến nhất khi tạo one-hot
MIN_SUPPORT_GRID = [0.2, 0.15, 0.1, 0.07, 0.05]
DEFAULT_MIN_SUPPORT = 0.1
SCALING_FRACTIONS = [0.1, 0.25, 0.5, 1.0]   # tỉ lệ số giao dịch khi đo khả năng mở rộng
MAX_ITEMSET_LEN = 4
MIN_CONF = 0.6
MIN_LIFT = 1.2

# --- Đánh giá ---
EVAL_USER_BINS = [0, 20, 50, 100, float("inf")]
LONG_TAIL_RATIO = 0.8      # đuôi dài = 80% số phim có ít rating nhất
COLD_START_NS = [1, 3, 5, 10]   # mô phỏng người dùng mới: số phim đã thích được cho biết
COLD_START_FRAC = 0.1      # tỉ lệ user đóng vai người dùng mới trong mô phỏng
TUNE_METRIC = "ndcg"       # chọn tham số trên validation theo NDCG@TOP_K

# Lưới tham số tune trên validation (run_eval.py). Giữ nhỏ để chạy vừa Kaggle CPU.
TUNE_GRID = {
    "assoc": {"min_support": [0.05, 0.1], "min_conf": [0.3, 0.5], "score_by": ["confidence", "conf_x_lift"],
              "agg": ["max", "sum"]},
    "pair_rules": {"min_support": [0.02, 0.01], "min_conf": [0.1, 0.3], "score_by": ["confidence", "conf_x_lift"],
                   "agg": ["max", "sum"]},
    "adaptive": {"max_rules": [100, 300], "min_conf": [0.1, 0.3], "score_by": ["confidence", "conf_x_lift"],
                 "agg": ["max", "sum"]},
    "item_cf": {"k_neighbors": [20, 50, 100], "sim": ["cosine", "jaccard"]},
    "user_cf": {"k_neighbors": [20, 50, 100]},
    "svd": {"n_factors": [20, 50, 100], "use_bias": [False, True]},
    "ease": {"reg": [100, 250, 500, 1000]},
    "hybrid": {"weights": [[0.3, 0.7], [0.5, 0.5], [0.7, 0.3]]},
}
