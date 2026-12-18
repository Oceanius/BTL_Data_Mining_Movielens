"""Cấu hình tập trung. KHÔNG hard-code tham số ở nơi khác, hãy import từ đây. Người phụ trách: A."""
import os
from pathlib import Path

# --- Môi trường & Hugging Face ---
IS_KAGGLE = Path("/kaggle/working").exists()
HF_REPO_ID = "Ares628/Movielens_datamining"
HF_REPO_TYPE = "dataset"
HF_RAW_SUBDIR = "raw/ml-latest-small"
HF_PROCESSED_SUBDIR = "processed"

# --- Đường dẫn ---
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MOVIELENS_DATA_DIR", str(ROOT_DIR / "data")))
RAW_DIR = DATA_DIR / "raw" / "ml-latest-small"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "reports" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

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
RELEVANT_THRESHOLD = 4.0   # rating >= ngưỡng này coi là "thích"

# --- Khai phá ---
TOP_N_ITEMS = 500                       # chỉ giữ N phim phổ biến nhất khi tạo one-hot
MIN_SUPPORT_GRID = [0.2, 0.15, 0.1, 0.07, 0.05]
DEFAULT_MIN_SUPPORT = 0.1
MAX_ITEMSET_LEN = 4
MIN_CONF = 0.6
MIN_LIFT = 1.2

# --- Đánh giá ---
EVAL_USER_BINS = [0, 20, 50, 100, float("inf")]
