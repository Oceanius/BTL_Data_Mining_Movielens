"""Bước 9: Trực quan hóa. Mọi hàm nhận dữ liệu và trả về matplotlib Figure (lưu bằng utils.save_fig). Người phụ trách: B (EDA), C (benchmark), D (luật), A (so sánh model)."""
from __future__ import annotations


# ---- EDA (B) ----


def plot_rating_hist(rating_dist):
    """Biểu đồ cột phân bố rating."""
    raise NotImplementedError


def plot_ratings_per_user(counts):
    """Histogram số rating mỗi user (thang log nếu cần)."""
    raise NotImplementedError


def plot_long_tail(counts):
    """Đường cong long-tail (hạng phim vs số rating, và tỉ lệ tích lũy)."""
    raise NotImplementedError


def plot_genre_bar(genre_stats):
    """Bar chart số phim/rating trung bình theo thể loại."""
    raise NotImplementedError


def plot_genre_heatmap(cooc):
    """Heatmap đồng xuất hiện thể loại."""
    raise NotImplementedError


def plot_ratings_over_time(ts_df):
    """Đường số rating theo thời gian."""
    raise NotImplementedError

# ---- Frequent itemsets (C) ----


def plot_itemset_sizes(freq):
    """Số itemset theo độ dài."""
    raise NotImplementedError


def plot_benchmark(bench_df):
    """Thời gian chạy, RAM, số itemset theo min_support cho từng thuật toán."""
    raise NotImplementedError


def plot_support_distribution(freq):
    """Phân bố support của các itemset."""
    raise NotImplementedError

# ---- Luật (D) ----


def plot_rules_scatter(rules):
    """Scatter support-confidence, màu theo lift."""
    raise NotImplementedError


def plot_rules_network(rules, movies, top_n: int = 30):
    """Đồ thị mạng (networkx) giữa các phim theo luật mạnh nhất."""
    raise NotImplementedError


def plot_rules_heatmap(rules):
    """Heatmap antecedent x consequent theo lift."""
    raise NotImplementedError


def plot_sensitivity(sens_df):
    """Số luật theo min_conf và min_lift."""
    raise NotImplementedError

# ---- Recommender (A) ----


def plot_model_comparison(results_df):
    """Bar chart so sánh các model theo metric."""
    raise NotImplementedError


def plot_metric_vs_k(results_df):
    """Đường metric theo k cho từng model."""
    raise NotImplementedError


def plot_cold_start(group_df):
    """Hiệu năng theo nhóm user ít/nhiều lịch sử."""
    raise NotImplementedError


def plot_accuracy_vs_diversity(results_df):
    """Scatter đánh đổi giữa độ chính xác và độ đa dạng/phủ."""
    raise NotImplementedError
