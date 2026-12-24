"""Bước 9: Trực quan hóa. Mọi hàm nhận dữ liệu và trả về matplotlib Figure (lưu bằng utils.save_fig). Người phụ trách: B (EDA), C (benchmark), D (luật), A (so sánh model)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .config import COL_RATING


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame thiếu các cột bắt buộc: {', '.join(missing)}")


def _show_no_data(ax: plt.Axes) -> None:
    ax.text(
        0.5, 0.5, "Không có dữ liệu", ha="center", va="center", transform=ax.transAxes
    )
    ax.set_axis_off()


# ---- EDA (B) ----


def plot_rating_hist(rating_dist: pd.DataFrame) -> Figure:
    """Biểu đồ cột phân bố rating."""
    _require_columns(rating_dist, [COL_RATING, "count"])
    fig, ax = plt.subplots(figsize=(8, 5))
    if rating_dist.empty:
        _show_no_data(ax)
    else:
        ax.bar(
            rating_dist[COL_RATING], rating_dist["count"], width=0.4, color="steelblue"
        )
        ax.set_xticks(rating_dist[COL_RATING])
        ax.set_xlabel("Rating")
        ax.set_ylabel("Số lượt rating")
        ax.set_title("Phân bố rating")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_ratings_per_user(counts: pd.Series) -> Figure:
    """Histogram số rating mỗi user (thang log nếu cần)."""
    values = pd.to_numeric(counts, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    if values.empty:
        _show_no_data(ax)
    else:
        ax.hist(values, bins="auto", color="steelblue", edgecolor="white")
        ax.set_xlabel("Số rating / user")
        ax.set_ylabel("Số user")
        ax.set_title("Phân bố số rating theo user")
        ax.grid(axis="y", alpha=0.25)
        if values.max() / max(values.min(), 1) >= 100:
            ax.set_yscale("log")
    fig.tight_layout()
    return fig


def plot_long_tail(counts: pd.Series | pd.DataFrame) -> Figure:
    """Đường cong long-tail (hạng phim vs số rating, và tỉ lệ tích lũy)."""
    if isinstance(counts, pd.Series):
        sorted_counts = counts.sort_values(ascending=False, kind="stable")
        total_ratings = sorted_counts.sum()
        curve = pd.DataFrame(
            {
                "movie_rank": range(1, len(sorted_counts) + 1),
                "rating_count": sorted_counts.to_numpy(),
                "cumulative_rating_share": (
                    sorted_counts.cumsum() / total_ratings
                    if total_ratings
                    else sorted_counts.astype(float)
                ).to_numpy(),
                "movie_share": (
                    pd.Series(range(1, len(sorted_counts) + 1), dtype="float64")
                    .div(len(sorted_counts))
                    .to_numpy()
                    if len(sorted_counts)
                    else []
                ),
            }
        )
    else:
        _require_columns(
            counts,
            [
                "movie_rank",
                "rating_count",
                "cumulative_rating_share",
                "movie_share",
            ],
        )
        curve = counts

    fig, ax = plt.subplots(figsize=(9, 5))
    if curve.empty:
        _show_no_data(ax)
    else:
        ax.plot(curve["movie_rank"], curve["rating_count"], color="steelblue")
        ax.set_xlabel("Hạng phim (phổ biến đến ít phổ biến)")
        ax.set_ylabel("Số lượt rating")
        ax.set_title("Phân bố long-tail của lượt rating")
        if (curve["rating_count"] > 0).all():
            ax.set_yscale("log")
        ax.grid(alpha=0.25)

        cumulative_ax = ax.twinx()
        cumulative_ax.plot(
            curve["movie_rank"],
            curve["cumulative_rating_share"],
            color="darkorange",
            label="Tỷ lệ rating tích lũy",
        )
        cumulative_ax.axhline(0.8, color="darkorange", linestyle="--", alpha=0.6)
        cumulative_ax.set_ylabel("Tỷ lệ rating tích lũy")
        cumulative_ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(
            [ax.lines[0], cumulative_ax.lines[0]],
            ["Số lượt rating", "Tỷ lệ rating tích lũy"],
            loc="center right",
        )
    fig.tight_layout()
    return fig


def plot_genre_bar(genre_stats: pd.DataFrame) -> Figure:
    """Bar chart số phim/rating trung bình theo thể loại."""
    _require_columns(genre_stats, ["genre", "movie_count", "mean_rating"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if genre_stats.empty:
        _show_no_data(ax)
    else:
        stats = genre_stats.sort_values("movie_count", ascending=False)
        positions = range(len(stats))
        ax.bar(positions, stats["movie_count"], color="steelblue", label="Số phim")
        ax.set_xticks(list(positions), stats["genre"], rotation=45, ha="right")
        ax.set_xlabel("Thể loại")
        ax.set_ylabel("Số phim")
        ax.set_title("Số phim và rating trung bình theo thể loại")
        rating_ax = ax.twinx()
        rating_ax.plot(
            list(positions),
            stats["mean_rating"],
            color="darkorange",
            marker="o",
            label="Rating trung bình",
        )
        rating_ax.set_ylabel("Rating trung bình")
        rating_ax.set_ylim(0, 5)
        ax.legend(loc="upper left")
        rating_ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_genre_heatmap(cooc: pd.DataFrame) -> Figure:
    """Heatmap đồng xuất hiện thể loại."""
    fig, ax = plt.subplots(
        figsize=(max(7, len(cooc.columns) * 0.65), max(6, len(cooc) * 0.55))
    )
    if cooc.empty:
        _show_no_data(ax)
    else:
        sns.heatmap(
            cooc,
            annot=len(cooc) <= 15,
            fmt="d",
            cmap="Blues",
            square=True,
            ax=ax,
        )
        ax.set_title("Số phim đồng thời thuộc hai thể loại")
        ax.set_xlabel("Thể loại")
        ax.set_ylabel("Thể loại")
    fig.tight_layout()
    return fig


def plot_ratings_over_time(ts_df: pd.DataFrame) -> Figure:
    """Đường số rating theo thời gian."""
    _require_columns(ts_df, ["date", "rating_count"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if ts_df.empty:
        _show_no_data(ax)
    else:
        ordered = ts_df.copy()
        ordered["date"] = pd.to_datetime(ordered["date"], errors="coerce")
        ordered = ordered.dropna(subset=["date"]).sort_values("date")
        if ordered.empty:
            _show_no_data(ax)
        else:
            ax.plot(
                ordered["date"],
                ordered["rating_count"],
                color="steelblue",
                marker="o",
                markersize=3,
            )
            ax.set_xlabel("Thời gian")
            ax.set_ylabel("Số lượt rating")
            ax.set_title("Số lượt rating theo thời gian")
            ax.tick_params(axis="x", labelrotation=45)
            ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ---- Frequent itemsets (C) ----


def plot_itemset_sizes(freq: pd.DataFrame) -> Figure:
    """Số itemset theo độ dài."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if freq.empty or "itemsets" not in freq.columns:
        _show_no_data(ax)
    else:
        counts = freq["itemsets"].map(len).value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color="steelblue")
        for idx, val in enumerate(counts.values):
            ax.text(idx, val, str(val), ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("Độ dài itemset (k)")
        ax.set_ylabel("Số lượng tập phổ biến")
        ax.set_title("Số lượng tập phổ biến theo độ dài")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_benchmark(bench_df: pd.DataFrame) -> Figure:
    """Thời gian chạy, RAM, số itemset theo min_support cho từng thuật toán."""
    _require_columns(
        bench_df, ["algorithm", "min_support", "time_sec", "memory_mb", "num_itemsets"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    if bench_df.empty:
        for ax in axes:
            _show_no_data(ax)
        fig.tight_layout()
        return fig

    ordered = bench_df.sort_values("min_support", ascending=False)
    metrics = [
        ("time_sec", "Thời gian chạy (giây)", "Thời gian theo min_support"),
        ("memory_mb", "RAM đỉnh cấp phát (MB)", "RAM theo min_support"),
        ("num_itemsets", "Số lượng itemset", "Số tập phổ biến theo min_support"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics):
        for algo, grp in ordered.groupby("algorithm"):
            ax.plot(
                grp["min_support"],
                grp[col],
                marker="o",
                label=algo,
            )
        ax.invert_xaxis()
        ax.set_xlabel("min_support")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    return fig


def plot_scaling(scaling_df: pd.DataFrame) -> Figure:
    """Thời gian chạy, RAM, số itemset theo số giao dịch cho từng thuật toán (min_support cố định)."""
    metrics = [
        ("time_sec", "Thời gian chạy (giây)", "Thời gian theo số giao dịch"),
        ("memory_mb", "RAM đỉnh cấp phát (MB)", "RAM theo số giao dịch"),
        ("num_itemsets", "Số lượng itemset", "Số tập phổ biến theo số giao dịch"),
    ]
    _require_columns(scaling_df, ["algorithm", "num_transactions", *(m[0] for m in metrics)])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (col, ylabel, title) in zip(axes, metrics):
        if scaling_df.empty:
            _show_no_data(ax)
            continue
        if col == "num_itemsets":        # mọi thuật toán cho cùng số itemset nên chỉ vẽ một đường
            grp = scaling_df.drop_duplicates("num_transactions").sort_values("num_transactions")
            ax.plot(grp["num_transactions"], grp[col], marker="o", color="gray")
        else:
            for algo, grp in scaling_df.sort_values("num_transactions").groupby("algorithm"):
                ax.plot(grp["num_transactions"], grp[col], marker="o", label=algo)
            ax.legend()
        ax.set_ylim(bottom=0)
        ax.set(xlabel="số giao dịch", ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_support_distribution(freq: pd.DataFrame) -> Figure:
    """Phân bố support của các itemset."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if freq.empty or "support" not in freq.columns:
        _show_no_data(ax)
    else:
        ax.hist(freq["support"], bins=30, color="steelblue", edgecolor="white")
        ax.set_xlabel("Support")
        ax.set_ylabel("Số lượng itemset")
        ax.set_title("Phân bố giá trị support của tập phổ biến")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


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


def plot_model_comparison(results_df: pd.DataFrame, k: int | None = None,
                          metrics: tuple = ("precision", "recall", "ndcg", "hit_rate")) -> Figure:
    """Bar chart so sánh các model theo metric tại một k (mặc định k = 10 nếu có, ngược lại k nhỏ nhất).

    results_df: bảng của evaluation.compare_models (cột model, k, precision, recall, ndcg, ...).
    """
    _require_columns(results_df, ["model", "k"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if results_df.empty:
        _show_no_data(ax)
        return fig
    if k is None:
        k = 10 if (results_df["k"] == 10).any() else int(results_df["k"].min())
    metrics = [m for m in metrics if m in results_df.columns]
    at_k = results_df[results_df["k"] == k].set_index("model")
    sub = at_k[metrics].sort_values(metrics[-1] if "ndcg" not in metrics else "ndcg", ascending=False)
    # Có cột <metric>_std (kết quả gộp nhiều seed) thì vẽ thanh sai số ± std
    std_cols = [f"{m}_std" for m in metrics]
    yerr = None
    if all(c in at_k.columns for c in std_cols):
        yerr = at_k.loc[sub.index, std_cols].set_axis(metrics, axis=1).fillna(0)
    sub.plot(kind="bar", ax=ax, width=0.8, colormap="tab10", yerr=yerr, capsize=2)
    title = f"So sánh các mô hình tại K = {k}"
    if yerr is not None and "n_seeds" in at_k.columns:
        title += f" (mean ± std, {int(at_k['n_seeds'].max())} seed)"
    ax.set(xlabel="", ylabel="giá trị", title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    ax.legend(title="metric")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_metric_vs_k(results_df: pd.DataFrame, metric: str = "ndcg") -> Figure:
    """Đường metric theo k cho từng model."""
    _require_columns(results_df, ["model", "k"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if results_df.empty or metric not in results_df.columns:
        _show_no_data(ax)
        return fig
    ax.set_prop_cycle(color=plt.get_cmap("tab20").colors)
    for model, grp in results_df.groupby("model", sort=False):
        grp = grp.sort_values("k")
        line, = ax.plot(grp["k"], grp[metric], marker="o", label=model)
        if f"{metric}_std" in grp.columns:          # dải ± std qua các seed
            std = grp[f"{metric}_std"].fillna(0)
            ax.fill_between(grp["k"], grp[metric] - std, grp[metric] + std, color=line.get_color(), alpha=0.15)
    ax.set(xlabel="K", ylabel=f"{metric}@K", title=f"{metric}@K theo từng mô hình")
    ax.set_xticks(sorted(results_df["k"].unique()))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cold_start(group_df: pd.DataFrame, metric: str = "ndcg") -> Figure:
    """Hiệu năng theo nhóm user ít/nhiều lịch sử.

    group_df: các bảng evaluate_by_user_group gộp lại, có thêm cột model (cột user_group, n_users, metric).
    Nếu không có cột model thì vẽ một model duy nhất.
    """
    _require_columns(group_df, ["user_group"])
    fig, ax = plt.subplots(figsize=(11, 5))
    if group_df.empty or metric not in group_df.columns:
        _show_no_data(ax)
        return fig
    df = group_df if "model" in group_df.columns else group_df.assign(model="model")
    order = list(dict.fromkeys(df["user_group"]))       # giữ thứ tự nhóm như khi tính
    pivot = df.pivot_table(index="user_group", columns="model", values=metric, sort=False).reindex(order)
    pivot.plot(kind="bar", ax=ax, width=0.8, colormap="tab20")
    if "n_users" in df.columns:
        n = df.drop_duplicates("user_group").set_index("user_group")["n_users"].reindex(order)
        ax.set_xticklabels([f"{g}\n(n={int(c)})" for g, c in n.items()], rotation=0)
    ax.set(xlabel="số rating trong train", ylabel=metric, title=f"{metric} theo nhóm người dùng")
    ax.legend(title="mô hình", loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cold_start_curve(cold_df: pd.DataFrame, metric: str = "ndcg") -> Figure:
    """Đường metric theo số phim đã thích được cho biết (mô phỏng người dùng mới).

    cold_df: bảng cold_start_simulation (cột model, n_items, metric, tùy chọn <metric>_std).
    """
    _require_columns(cold_df, ["model", "n_items"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if cold_df.empty or metric not in cold_df.columns:
        _show_no_data(ax)
        return fig
    for model, grp in cold_df.groupby("model", sort=False):
        grp = grp.sort_values("n_items")
        yerr = grp[f"{metric}_std"].fillna(0) if f"{metric}_std" in grp.columns else None
        ax.errorbar(grp["n_items"], grp[metric], yerr=yerr, marker="o", capsize=2, label=model)
    k = int(cold_df["k"].max()) if "k" in cold_df.columns else 10
    ax.set(xlabel="số phim đã thích được cho biết (n)", ylabel=f"{metric}@{k}",
           title=f"Mô phỏng người dùng mới: {metric}@{k} theo số phim đầu vào")
    ax.set_xticks(sorted(cold_df["n_items"].unique()))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_accuracy_vs_diversity(results_df: pd.DataFrame, k: int | None = None,
                               x: str = "coverage", y: str = "ndcg") -> Figure:
    """Scatter đánh đổi giữa độ chính xác (y) và độ phủ/độ mới (x) tại một k."""
    _require_columns(results_df, ["model", "k"])
    fig, ax = plt.subplots(figsize=(9, 6))
    if results_df.empty or x not in results_df.columns or y not in results_df.columns:
        _show_no_data(ax)
        return fig
    if k is None:
        k = 10 if (results_df["k"] == 10).any() else int(results_df["k"].min())
    sub = results_df[results_df["k"] == k]
    ax.scatter(sub[x], sub[y], s=80, c=range(len(sub)), cmap="tab20")
    for _, row in sub.iterrows():
        ax.annotate(row["model"], (row[x], row[y]), textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel=x, ylabel=f"{y}@{k}", title=f"Đánh đổi {y} và {x} (K = {k})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_split_comparison(random_summary: pd.DataFrame, temporal: pd.DataFrame, metric: str = "ndcg",
                          k: int | None = None) -> Figure:
    """So sánh metric@k của từng model giữa chia ngẫu nhiên (mean ± std qua seed) và chia theo thời gian.

    Nếu thứ hạng các model giống nhau ở hai cách chia thì kết luận vững hơn.
    """
    _require_columns(random_summary, ["model", "k"])
    _require_columns(temporal, ["model", "k"])
    fig, ax = plt.subplots(figsize=(10, 5))
    if random_summary.empty or temporal.empty or metric not in random_summary.columns:
        _show_no_data(ax)
        return fig
    if k is None:
        k = 10 if (random_summary["k"] == 10).any() else int(random_summary["k"].min())
    rnd = random_summary[random_summary["k"] == k].set_index("model")
    tmp = temporal[temporal["k"] == k].set_index("model")
    order = rnd[metric].sort_values(ascending=False).index
    df = pd.DataFrame({"ngẫu nhiên (mean ± std)": rnd[metric].reindex(order),
                       "theo thời gian": tmp[metric].reindex(order)})
    yerr = None
    if f"{metric}_std" in rnd.columns:
        yerr = pd.DataFrame({"ngẫu nhiên (mean ± std)": rnd[f"{metric}_std"].reindex(order).fillna(0),
                             "theo thời gian": 0.0}, index=order)
    df.plot(kind="bar", ax=ax, width=0.8, color=["steelblue", "darkorange"], yerr=yerr, capsize=2)
    ax.set(xlabel="", ylabel=f"{metric}@{k}", title=f"{metric}@{k}: chia ngẫu nhiên và chia theo thời gian")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
