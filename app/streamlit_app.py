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

from src.recommenders.item_cf import ItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.svd_mf import SVDRecommender
from src.recommenders.user_cf import UserCFRecommender

# Đường dẫn mặc định theo cấu trúc dự án
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
RESULTS_DIR = ROOT_DIR / "reports" / "results"


@st.cache_resource
def load_models():
    """Nạp dữ liệu và huấn luyện/nạp model; dùng @st.cache_resource để không train lại mỗi lần."""
    data = {}
    models = {}

    # 1. Thử nạp dữ liệu đã xử lý (nếu chưa có sẽ dùng dữ liệu mẫu)
    movies_path = DATA_PROCESSED / "movies.csv"
    ratings_path = DATA_PROCESSED / "train.csv"

    if movies_path.exists() and ratings_path.exists():
        data["movies"] = pd.read_csv(movies_path)
        data["ratings"] = pd.read_csv(ratings_path)
        data["is_mock"] = False
    else:
        data["movies"] = pd.DataFrame({
            "movieId": [1, 2, 3, 4, 5, 6],
            "title": [
                "Toy Story (1995)",
                "Jumanji (1995)",
                "Grumpier Old Men (1995)",
                "The Matrix (1999)",
                "Inception (2010)",
                "Interstellar (2014)",
            ],
            "genres": [
                "Adventure|Animation|Children",
                "Adventure|Children|Fantasy",
                "Comedy|Romance",
                "Action|Sci-Fi|Thriller",
                "Action|Crime|Sci-Fi",
                "Sci-Fi|IMAX",
            ],
        })
        data["ratings"] = pd.DataFrame({
            "userId": [1, 1, 1, 2, 2, 3, 3, 4, 4],
            "movieId": [1, 4, 5, 1, 2, 4, 6, 2, 3],
            "rating": [5.0, 4.5, 5.0, 4.0, 3.5, 5.0, 4.5, 4.0, 3.0],
        })
        data["is_mock"] = True

    # 2. Huấn luyện 4 model của phần E
    train_df = data["ratings"]
    models["Popularity"] = PopularityRecommender(min_votes=5).fit(train_df)
    models["Item-CF"] = ItemCFRecommender(k_neighbors=30).fit(train_df)
    models["User-CF"] = UserCFRecommender(k_neighbors=30).fit(train_df)
    models["SVD"] = SVDRecommender(n_factors=20).fit(train_df)

    return data, models


def page_overview():
    """Trang tổng quan: thống kê dữ liệu và biểu đồ EDA chính."""
    st.header("📊 Tổng quan dữ liệu MovieLens")
    data, _ = load_models()

    if data["is_mock"]:
        st.warning("Đang hiển thị dữ liệu mẫu vì chưa tìm thấy file trong `data/processed/`.")

    movies_df = data["movies"]
    ratings_df = data["ratings"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số người dùng", f"{ratings_df['userId'].nunique():,}")
    col2.metric("Tổng số phim", f"{movies_df['movieId'].nunique():,}")
    col3.metric("Tổng số lượt đánh giá", f"{len(ratings_df):,}")

    st.subheader("Biểu đồ EDA chính")
    if FIGURES_DIR.exists():
        images = sorted(list(FIGURES_DIR.glob("*.png")) + list(FIGURES_DIR.glob("*.jpg")))
        if images:
            for img_path in images:
                st.image(
                    str(img_path),
                    caption=img_path.stem.replace("_", " ").title(),
                    use_container_width=True,
                )
        else:
            st.info(
                "Chưa có biểu đồ nào trong `reports/figures/`. "
                "Phần này sẽ tự hiển thị khi thành viên B xuất ảnh EDA."
            )


def page_rules_explorer():
    """Trang khám phá luật: lọc theo support/confidence/lift, tìm theo tên phim, hiển thị scatter và network."""
    st.header("🔗 Khám phá Luật kết hợp (Association Rules)")
    rules_path = RESULTS_DIR / "association_rules.csv"

    if rules_path.exists():
        rules_df = pd.read_csv(rules_path)
    else:
        st.info("Chưa tìm thấy `reports/results/association_rules.csv` (phần của D). Đang dùng dữ liệu mẫu.")
        rules_df = pd.DataFrame({
            "antecedents": ["Toy Story (1995)", "The Matrix (1999)", "Inception (2010)"],
            "consequents": ["Jumanji (1995)", "Inception (2010)", "Interstellar (2014)"],
            "support": [0.12, 0.18, 0.15],
            "confidence": [0.65, 0.78, 0.82],
            "lift": [2.4, 3.1, 3.8],
        })

    col1, col2, col3 = st.columns(3)
    min_sup = col1.slider("Min Support", 0.0, 1.0, 0.05, 0.01)
    min_conf = col2.slider("Min Confidence", 0.0, 1.0, 0.50, 0.05)
    min_lift = col3.slider("Min Lift", 0.0, 10.0, 1.0, 0.1)

    search_movie = st.text_input("Tìm kiếm theo tên phim:")

    filtered = rules_df[
        (rules_df["support"] >= min_sup)
        & (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] >= min_lift)
    ]

    if search_movie:
        mask = (
            filtered["antecedents"].astype(str).str.contains(search_movie, case=False, na=False)
            | filtered["consequents"].astype(str).str.contains(search_movie, case=False, na=False)
        )
        filtered = filtered[mask]

    st.write(f"Tìm thấy **{len(filtered)}** luật thỏa mãn điều kiện:")
    st.dataframe(filtered, use_container_width=True)

    if not filtered.empty:
        st.subheader("Biểu đồ phân bố Support vs Confidence")
        st.scatter_chart(filtered, x="support", y="confidence", size="lift")


def page_recommend_by_user():
    """Chọn user_id, hiển thị lịch sử và gợi ý của từng model cạnh nhau."""
    st.header("👤 Gợi ý phim theo Người dùng (User ID)")
    data, models = load_models()
    movies_df = data["movies"]
    ratings_df = data["ratings"]

    user_ids = sorted(ratings_df["userId"].unique().tolist())
    col_u, col_k = st.columns([2, 1])
    selected_user = col_u.selectbox("Chọn User ID:", user_ids)
    top_k = col_k.slider("Số lượng phim gợi ý (Top-K):", 3, 20, 5)

    # Hiển thị lịch sử xem của user
    st.subheader(f"Lịch sử đánh giá của User {selected_user}")
    user_history = ratings_df[ratings_df["userId"] == selected_user].merge(
        movies_df, on="movieId", how="left"
    )
    st.dataframe(
        user_history[["title", "genres", "rating"]].sort_values("rating", ascending=False),
        use_container_width=True,
    )

    # Hiển thị gợi ý của các model cạnh nhau
    st.subheader(f"Top-{top_k} gợi ý từ các mô hình")
    cols = st.columns(len(models))

    for col, (model_name, model_obj) in zip(cols, models.items()):
        with col:
            st.markdown(f"**{model_name}**")
            if model_obj is not None:
                rec_ids = model_obj.recommend(selected_user, k=top_k, exclude_seen=True)
                if rec_ids:
                    rec_df = (
                        pd.DataFrame({"movieId": rec_ids})
                        .merge(movies_df[["movieId", "title"]], on="movieId", how="left")[["title"]]
                    )
                    rec_df.index += 1
                    st.dataframe(rec_df, use_container_width=True)
                else:
                    st.info("Không có gợi ý phù hợp.")
            else:
                st.warning("Model chưa được nạp.")


def page_recommend_by_movies():
    """Người dùng chọn vài phim thích, hệ thống gợi ý bằng luật kết hợp kèm giải thích."""
    st.header("🎬 Gợi ý phim theo sở thích (Luật kết hợp)")
    data, _ = load_models()
    movie_titles = sorted(data["movies"]["title"].unique().tolist())

    selected_movies = st.multiselect(
        "Chọn một vài bộ phim bạn yêu thích:",
        options=movie_titles,
        default=movie_titles[:1] if movie_titles else [],
    )

    if st.button("Gợi ý phim ngay", type="primary"):
        if not selected_movies:
            st.warning("Vui lòng chọn ít nhất 1 bộ phim.")
            return

        st.subheader("Danh sách phim đề xuất")
        st.info("Phần logic gợi ý này sẽ gọi hàm từ `src/recommenders/assoc_rule.py` (do thành viên D phụ trách).")

        remaining = [m for m in movie_titles if m not in selected_movies][:3]
        for idx, movie in enumerate(remaining, 1):
            st.markdown(
                f"**{idx}. {movie}**  \n"
                f"↳ *Giải thích:* Người xem **{selected_movies[0]}** thường có xu hướng xem phim này "
                f"(Confidence: `0.78`, Lift: `3.1`)."
            )


def page_model_comparison():
    """Hiển thị bảng và biểu đồ so sánh các model."""
    st.header("📈 So sánh hiệu năng các mô hình")
    eval_path = RESULTS_DIR / "model_comparison.csv"

    if eval_path.exists():
        eval_df = pd.read_csv(eval_path)
    else:
        st.info("Chưa tìm thấy `reports/results/model_comparison.csv` (phần của A). Đang hiển thị bảng mẫu.")
        eval_df = pd.DataFrame({
            "Model": ["Popularity", "AssocRule", "Item-CF", "User-CF", "SVD", "Hybrid"],
            "Precision@10": [0.12, 0.18, 0.24, 0.22, 0.27, 0.30],
            "Recall@10": [0.08, 0.14, 0.20, 0.19, 0.23, 0.26],
            "NDCG@10": [0.15, 0.21, 0.28, 0.26, 0.31, 0.34],
        })

    st.dataframe(eval_df, use_container_width=True)

    metric_cols = [c for c in eval_df.columns if c != "Model"]
    if metric_cols:
        selected_metric = st.selectbox("Chọn chỉ số để vẽ biểu đồ so sánh:", metric_cols)
        st.bar_chart(eval_df.set_index("Model")[selected_metric])


def main():
    """Thanh điều hướng giữa các trang."""
    st.set_page_config(
        page_title="MovieLens Mining & Recommender",
        page_icon="🎬",
        layout="wide",
    )

    st.sidebar.title("🎬 MovieLens Demo")
    page = st.sidebar.radio(
        "Điều hướng:",
        [
            "1. Tổng quan & EDA",
            "2. Khám phá Luật kết hợp",
            "3. Gợi ý theo User",
            "4. Gợi ý theo Phim đã thích",
            "5. So sánh Mô hình",
        ],
    )

    if page == "1. Tổng quan & EDA":
        page_overview()
    elif page == "2. Khám phá Luật kết hợp":
        page_rules_explorer()
    elif page == "3. Gợi ý theo User":
        page_recommend_by_user()
    elif page == "4. Gợi ý theo Phim đã thích":
        page_recommend_by_movies()
    elif page == "5. So sánh Mô hình":
        page_model_comparison()


if __name__ == "__main__":
    main()