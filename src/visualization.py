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
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=18, alpha=0.75)
    fig.colorbar(sc, ax=ax, label="lift")
    ax.set(xlabel="support", ylabel="confidence", title=f"Luật kết hợp: support - confidence ({len(rules)} luật)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_rules_network(rules, movies, top_n: int = 30):
    """Đồ thị mạng (networkx) giữa các phim theo luật mạnh nhất.

    Nút = phim; cạnh có hướng antecedent -> consequent, độ dày theo lift. Lấy top_n luật theo lift.
    Luật có nhiều phim ở vế trái sẽ vẽ một cạnh từ mỗi phim đó tới phim vế phải.
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    from src import config
    from src.rules import _short_title
    id2t = dict(zip(movies[config.COL_ITEM], movies[config.COL_TITLE]))
    def name(i):                                   # rút gọn nhãn dài cho đỡ chồng nhau
        t = _short_title(id2t.get(i, str(i)))
        return t if len(t) <= 26 else t[:25] + "…"
    top = rules.sort_values(["lift", "confidence"], ascending=False).head(top_n)
    g = nx.DiGraph()
    for _, r in top.iterrows():
        for a in r["antecedents"]:
            for c in r["consequents"]:
                g.add_edge(name(a), name(c), lift=float(r["lift"]))
    fig, ax = plt.subplots(figsize=(13, 9))
    if g.number_of_edges() == 0:
        ax.text(0.5, 0.5, "Không có luật", ha="center"); ax.axis("off"); return fig
    pos = nx.spring_layout(g, seed=config.SEED, k=2.5 / max(len(g) ** 0.5, 1), iterations=200)
    lifts = [g[u][v]["lift"] for u, v in g.edges]
    deg = dict(g.degree)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=[300 + 150 * deg[n] for n in g], node_color="#9ecae1")
    nx.draw_networkx_edges(g, pos, ax=ax, width=[0.6 + 0.6 * l for l in lifts], edge_color=lifts,
                           edge_cmap=plt.cm.Reds, edge_vmin=min(lifts) - 1.0, edge_vmax=max(lifts), arrows=True, arrowsize=14, alpha=0.8)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=8)
    ax.set_title(f"Mạng luật kết hợp (top {top_n} luật theo lift)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_rules_heatmap(rules, movies=None, top_n: int = 15):
    """Heatmap antecedent x consequent theo lift.

    Hàng/cột là các antecedent/consequent xuất hiện nhiều nhất (top_n mỗi bên); ô = lift lớn nhất
    của các luật tương ứng (trống = không có luật). movies: nếu có thì hiện tên phim thay vì ID.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from src import config
    from src.rules import _short_title
    id2t = dict(zip(movies[config.COL_ITEM], movies[config.COL_TITLE])) if movies is not None else {}
    name = lambda i: _short_title(id2t.get(i, str(i)))
    lab = lambda s: ", ".join(name(i) for i in sorted(s))
    df = rules.assign(a=rules["antecedents"].map(lab), c=rules["consequents"].map(lab))
    rows = df["a"].value_counts().head(top_n).index
    cols = df["c"].value_counts().head(top_n).index
    piv = df[df["a"].isin(rows) & df["c"].isin(cols)].pivot_table(index="a", columns="c", values="lift", aggfunc="max")
    fig, ax = plt.subplots(figsize=(10, 7))
    if piv.empty:
        ax.text(0.5, 0.5, "Không đủ dữ liệu", ha="center"); ax.axis("off"); return fig
    im = ax.imshow(np.ma.masked_invalid(piv.values), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
    ax.set(xlabel="Consequent (vế phải)", ylabel="Antecedent (vế trái)", title="Lift theo cặp antecedent - consequent")
    fig.colorbar(im, ax=ax, label="lift")
    fig.tight_layout()
    return fig


def plot_sensitivity(sens_df):
    """Số luật theo min_conf và min_lift. sens_df: kết quả rules.sensitivity_analysis (hàng=min_conf, cột=min_lift)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(sens_df.values.astype(float), cmap="Blues", aspect="auto")
    ax.set_xticks(range(sens_df.shape[1])); ax.set_xticklabels(sens_df.columns)
    ax.set_yticks(range(sens_df.shape[0])); ax.set_yticklabels(sens_df.index)
    vmax = float(sens_df.values.max()) or 1.0
    for i in range(sens_df.shape[0]):
        for j in range(sens_df.shape[1]):
            v = sens_df.values[i, j]
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > vmax / 2 else "black")
    ax.set(xlabel="min_lift", ylabel="min_conf", title="Số luật theo ngưỡng confidence và lift")
    fig.colorbar(im, ax=ax, label="số luật")
    fig.tight_layout()
    return fig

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
