"""Demo Streamlit. Chạy: streamlit run app/streamlit_app.py. Người phụ trách: E (phần luật: D)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Thêm thư mục gốc dự án vào sys.path để import được package `src`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config
from src.config import COL_ITEM, COL_TITLE, COL_USER
from src.preprocessing import load_processed
from src.recommenders.assoc_rule import AssocRuleRecommender
from src.recommenders.ease import EASERecommender
from src.recommenders.item_cf import ItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.svd_mf import SVDRecommender
from src.recommenders.user_cf import UserCFRecommender

# Thư mục kết quả lấy từ config (đổi được bằng MOVIELENS_REPORTS_DIR)
FIGURES_DIR = config.FIGURES_DIR
RESULTS_DIR = config.RESULTS_DIR
RULE_MODEL = "Luật kết hợp"
PAIR_MIN_SUPPORT = 0.01


def _mock_data() -> dict:
    """Dữ liệu mẫu nhỏ để app vẫn chạy khi chưa có data/processed."""
    movies = pd.DataFrame({
        COL_ITEM: [1, 2, 3, 4, 5, 6],
        COL_TITLE: ["Toy Story (1995)", "Jumanji (1995)", "Grumpier Old Men (1995)",
                    "The Matrix (1999)", "Inception (2010)", "Interstellar (2014)"],
        "genres": ["Adventure|Animation|Children", "Adventure|Children|Fantasy", "Comedy|Romance",
                   "Action|Sci-Fi|Thriller", "Action|Crime|Sci-Fi", "Sci-Fi|IMAX"],
    })
    ratings = pd.DataFrame({
        COL_USER: [1, 1, 1, 2, 2, 3, 3, 4, 4],
        COL_ITEM: [1, 4, 5, 1, 2, 4, 6, 2, 3],
        "rating": [5.0, 4.5, 5.0, 4.0, 3.5, 5.0, 4.5, 4.0, 3.0],
    })
    return {"movies": movies, "ratings": ratings, "is_mock": True}


@st.cache_resource
def load_models():
    """Nạp dữ liệu và huấn luyện model; dùng @st.cache_resource để không train lại mỗi lần."""
    try:
        train_df, _, movies_df = load_processed()
        data = {"movies": movies_df, "ratings": train_df, "is_mock": False}
    except FileNotFoundError:
        data = _mock_data()

    train_df = data["ratings"]
    # Dữ liệu mẫu quá ít nên hạ ngưỡng support/confidence để vẫn có luật
    min_support, min_conf = (0.25, 0.3) if data["is_mock"] else (config.DEFAULT_MIN_SUPPORT, 0.3)
    models = {
        RULE_MODEL: AssocRuleRecommender(min_support=min_support, min_conf=min_conf, min_lift=1.0,
                                         max_len=3, top_n_items=None,
                                         algo="fpgrowth_projected",
                                         fallback=PopularityRecommender(strategy="likes")).fit(train_df),
        "Popularity": PopularityRecommender(strategy="likes").fit(train_df),
        "Item-CF": ItemCFRecommender(k_neighbors=30).fit(train_df),
        "User-CF": UserCFRecommender(k_neighbors=30).fit(train_df),
        "SVD": SVDRecommender(n_factors=20, use_bias=False).fit(train_df),
        "EASE": EASERecommender().fit(train_df),
    }
    return data, models


@st.cache_resource(show_spinner="Đang khai phá luật cặp...")
def load_pair_model() -> AssocRuleRecommender:
    """Luật cặp A -> B cho trang "Thường được thích cùng".

    Ngưỡng support thấp hơn mô hình luật chính (theo tham số PairRule đã tune) để phủ được nhiều phim hơn.
    """
    data, _ = load_models()
    min_support = 0.25 if data["is_mock"] else PAIR_MIN_SUPPORT
    min_lift = 1.0 if data["is_mock"] else config.MIN_LIFT
    return AssocRuleRecommender(min_support=min_support, min_conf=0.1, min_lift=min_lift, max_len=2, top_n_items=None,
                                algo="fpgrowth_projected").fit(data["ratings"])


def _titles(movies_df: pd.DataFrame) -> dict:
    return dict(zip(movies_df[COL_ITEM], movies_df[COL_TITLE]))


def page_overview():
    """Trang tổng quan: thống kê dữ liệu và biểu đồ EDA chính."""
    st.header("📊 Tổng quan dữ liệu MovieLens")
    data, _ = load_models()

    if data["is_mock"]:
        st.warning("Đang hiển thị dữ liệu mẫu vì chưa tìm thấy dữ liệu đã xử lý "
                   f"(`{config.PROCESSED_DIR}`). Chạy `python scripts/run_preprocess.py` trước.")
    else:
        st.caption(f"Bộ dữ liệu: **{config.DATASET}** (tập train)")

    movies_df, ratings_df = data["movies"], data["ratings"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số người dùng", f"{ratings_df[COL_USER].nunique():,}")
    col2.metric("Tổng số phim", f"{movies_df[COL_ITEM].nunique():,}")
    col3.metric("Tổng số lượt đánh giá", f"{len(ratings_df):,}")

    st.subheader("Biểu đồ chính")
    images = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if images:
        for img_path in images:
            st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), width="stretch")
    else:
        st.info(f"Chưa có biểu đồ nào trong `{FIGURES_DIR}`.")


def page_rules_explorer():
    """Trang khám phá luật: lọc theo support/confidence/lift, tìm theo tên phim, hiển thị scatter."""
    st.header("🔗 Khám phá Luật kết hợp (Association Rules)")
    rules_path = RESULTS_DIR / "rules_filtered.csv"   # do scripts/run_rules.py tạo ra

    if rules_path.exists():
        rules_df = pd.read_csv(rules_path)
        # run_rules lưu tên phim ở cột *_str; đổi tên để hiển thị
        rules_df = rules_df.rename(columns={"antecedents_str": "antecedents", "consequents_str": "consequents"})
    else:
        st.info(f"Chưa tìm thấy `{rules_path}`. Chạy `python scripts/run_rules.py` trước. Đang dùng dữ liệu mẫu.")
        rules_df = pd.DataFrame({
            "antecedents": ["{Toy Story}", "{The Matrix}", "{Inception}"],
            "consequents": ["{Jumanji}", "{Inception}", "{Interstellar}"],
            "support": [0.12, 0.18, 0.15],
            "confidence": [0.65, 0.78, 0.82],
            "lift": [2.4, 3.1, 3.8],
        })

    col1, col2, col3 = st.columns(3)
    min_sup = col1.slider("Min Support", 0.0, 1.0, 0.05, 0.01)
    min_conf = col2.slider("Min Confidence", 0.0, 1.0, 0.50, 0.05)
    min_lift = col3.slider("Min Lift", 0.0, 10.0, 1.0, 0.1)
    search_movie = st.text_input("Tìm kiếm theo tên phim:")

    filtered = rules_df[(rules_df["support"] >= min_sup) & (rules_df["confidence"] >= min_conf)
                        & (rules_df["lift"] >= min_lift)]
    if search_movie:
        mask = (filtered["antecedents"].astype(str).str.contains(search_movie, case=False, na=False, regex=False)
                | filtered["consequents"].astype(str).str.contains(search_movie, case=False, na=False, regex=False))
        filtered = filtered[mask]

    show = [c for c in ["antecedents", "consequents", "support", "confidence", "lift", "franchise"]
            if c in filtered.columns]
    st.write(f"Tìm thấy **{len(filtered)}** luật thỏa mãn điều kiện:")
    st.dataframe(filtered[show].sort_values("lift", ascending=False), width="stretch")
    if not filtered.empty:
        st.subheader("Biểu đồ phân bố Support vs Confidence")
        st.scatter_chart(filtered, x="support", y="confidence", size="lift")


def page_recommend_by_user():
    """Chọn user_id, hiển thị lịch sử và gợi ý của từng model cạnh nhau."""
    st.header("👤 Gợi ý phim theo Người dùng (User ID)")
    data, models = load_models()
    movies_df, ratings_df = data["movies"], data["ratings"]

    user_ids = sorted(ratings_df[COL_USER].unique().tolist())
    col_u, col_k = st.columns([2, 1])
    selected_user = col_u.selectbox("Chọn User ID:", user_ids)
    top_k = col_k.slider("Số lượng phim gợi ý (Top-K):", 3, 20, 5)

    st.subheader(f"Lịch sử đánh giá của User {selected_user}")
    # train.parquet đã có sẵn title/genres: bỏ đi trước khi merge để không sinh cột title_x/title_y
    history = ratings_df[ratings_df[COL_USER] == selected_user]
    history = history.drop(columns=[c for c in (COL_TITLE, "genres") if c in history.columns])
    user_history = history.merge(movies_df[[COL_ITEM, COL_TITLE, "genres"]], on=COL_ITEM, how="left")
    st.dataframe(user_history[[COL_TITLE, "genres", "rating"]].sort_values("rating", ascending=False),
                 width="stretch")

    st.subheader(f"Top-{top_k} gợi ý từ các mô hình")
    titles = _titles(movies_df)
    cols = st.columns(len(models))
    for col, (model_name, model_obj) in zip(cols, models.items()):
        with col:
            st.markdown(f"**{model_name}**")
            rec_ids = model_obj.recommend(selected_user, k=top_k, exclude_seen=True)
            if rec_ids:
                rec_df = pd.DataFrame({"title": [titles.get(m, m) for m in rec_ids]})
                rec_df.index += 1
                st.dataframe(rec_df, width="stretch")
            else:
                st.info("Không có gợi ý phù hợp.")

    # Giải thích cho gợi ý của mô hình luật
    rule_model = models[RULE_MODEL]
    with st.expander("Vì sao mô hình luật gợi ý các phim này?"):
        for m in rule_model.recommend(selected_user, k=top_k):
            rules = rule_model.explain(selected_user, m)
            if rules:
                r = rules[0]
                because = ", ".join(str(titles.get(i, i)) for i in r["antecedents"])
                st.markdown(f"- **{titles.get(m, m)}**: vì bạn đã thích *{because}* "
                            f"(confidence `{r['confidence']:.2f}`, lift `{r['lift']:.2f}`)")
            else:
                st.markdown(f"- **{titles.get(m, m)}**: phim phổ biến (không có luật khớp)")


def page_recommend_by_movies():
    """Người dùng chọn vài phim thích, hệ thống gợi ý bằng luật kết hợp kèm giải thích."""
    st.header("🎬 Gợi ý phim theo sở thích (Luật kết hợp)")
    data, models = load_models()
    rule_model = models[RULE_MODEL]
    titles = _titles(data["movies"])
    title_to_id = {t: i for i, t in titles.items()}

    selected_movies = st.multiselect("Chọn một vài bộ phim bạn yêu thích:", options=sorted(title_to_id))
    top_k = st.slider("Số phim gợi ý:", 3, 20, 10)

    if st.button("Gợi ý phim ngay", type="primary"):
        if not selected_movies:
            st.warning("Vui lòng chọn ít nhất 1 bộ phim.")
            return
        liked = [title_to_id[t] for t in selected_movies]
        st.subheader("Danh sách phim đề xuất")
        for idx, m in enumerate(rule_model.recommend_from_items(liked, k=top_k), start=1):
            rules = rule_model.explain_items(liked, m)
            if rules:
                r = rules[0]
                because = ", ".join(str(titles.get(i, i)) for i in r["antecedents"])
                st.markdown(f"**{idx}. {titles.get(m, m)}**  \n"
                            f"↳ *Vì bạn đã thích* **{because}** "
                            f"(confidence `{r['confidence']:.2f}`, lift `{r['lift']:.2f}`, {len(rules)} luật)")
            else:
                st.markdown(f"**{idx}. {titles.get(m, m)}**  \n↳ *Phim phổ biến* (chưa có luật khớp với lựa chọn của bạn)")


def page_liked_together():
    """Chọn một phim, hiển thị các phim thường được thích cùng theo luật cặp, kèm confidence và lift."""
    st.header("🤝 Thường được thích cùng")
    data, _ = load_models()
    pair_model = load_pair_model()
    ratings_df = data["ratings"]
    titles = _titles(data["movies"])

    # Phim được thích nhiều nhất đứng đầu danh sách
    liked = ratings_df[ratings_df["rating"] >= pair_model.threshold]
    n_likes = liked[COL_ITEM].value_counts()
    n_users = liked[COL_USER].nunique()

    orders = {"Confidence × Lift": "conf_x_lift", "Confidence": "confidence", "Lift": "lift"}
    col_m, col_s, col_k = st.columns([3, 2, 1])
    movie = col_m.selectbox("Chọn một bộ phim:", n_likes.index.tolist(), format_func=lambda m: str(titles.get(m, m)))
    order = col_s.selectbox("Xếp theo:", list(orders))
    top_k = col_k.slider("Số phim:", 3, 20, 10)

    title, count = titles.get(movie, movie), int(n_likes[movie])
    st.caption(f"{count:,} trên {n_users:,} người dùng thích phim này.")
    related = pair_model.related_items(movie, k=top_k, sort_by=orders[order])
    if related.empty:
        st.info(f"Chưa có luật nào cho phim này. Một luật cần ít nhất {pair_model.min_support:.0%} người dùng "
                f"thích cả hai phim, confidence từ {pair_model.min_conf:.0%} và lift từ {pair_model.min_lift:g}.")
        return

    st.subheader(f"Người thích {title} cũng thường thích")
    table = pd.DataFrame({
        "Phim": [str(titles.get(m, m)) for m in related[COL_ITEM]],
        "Số người thích cả hai": (related["support"] * n_users).round().astype(int),
        "Confidence": related["confidence"].map("{:.1%}".format),
        "Lift": related["lift"].round(2),
    })
    table.index += 1
    st.dataframe(table, width="stretch")
    st.caption("Confidence: tỉ lệ người thích phim đã chọn cũng thích phim này. "
               "Lift: gấp bao nhiêu lần so với tỉ lệ thích phim này trên toàn bộ người dùng.")


def page_model_comparison():
    """Hiển thị bảng và biểu đồ so sánh các model (kết quả của scripts/run_eval.py)."""
    st.header("📈 So sánh hiệu năng các mô hình")
    eval_path = RESULTS_DIR / "model_comparison.csv"
    if not eval_path.exists():
        st.info(f"Chưa tìm thấy `{eval_path}`. Chạy `python scripts/run_eval.py` để tạo kết quả.")
        return

    eval_df = pd.read_csv(eval_path)
    k = st.selectbox("K:", sorted(eval_df["k"].unique()),
                     index=sorted(eval_df["k"].unique()).index(config.TOP_K) if config.TOP_K in set(eval_df["k"]) else 0)
    sub = eval_df[eval_df["k"] == k].set_index("model")
    metric_cols = [c for c in ["precision", "recall", "hit_rate", "ndcg", "map", "coverage", "novelty", "long_tail_share",
                               "fallback_rate", "rule_user_coverage", "latency_ms_p95"] if c in sub.columns]
    st.dataframe(sub[metric_cols].round(4), width="stretch")
    if "n_seeds" in sub.columns:
        st.caption(f"Giá trị trung bình qua {int(sub['n_seeds'].max())} seed (chia ngẫu nhiên 80/20 theo user). "
                   "Độ lệch chuẩn nằm trong các cột *_std của model_comparison.csv.")
    selected_metric = st.selectbox("Chọn chỉ số để vẽ biểu đồ so sánh:", metric_cols,
                                   index=metric_cols.index("ndcg") if "ndcg" in metric_cols else 0)
    st.bar_chart(sub[selected_metric])


def main():
    """Thanh điều hướng giữa các trang."""
    st.set_page_config(page_title="MovieLens Mining & Recommender", page_icon="🎬", layout="wide")
    st.sidebar.title("🎬 MovieLens Demo")
    pages = {
        "1. Tổng quan & EDA": page_overview,
        "2. Khám phá Luật kết hợp": page_rules_explorer,
        "3. Gợi ý theo User": page_recommend_by_user,
        "4. Gợi ý theo Phim đã thích": page_recommend_by_movies,
        "5. Thường được thích cùng": page_liked_together,
        "6. So sánh Mô hình": page_model_comparison,
    }
    page = st.sidebar.radio("Điều hướng:", list(pages))
    pages[page]()


if __name__ == "__main__":
    main()
