"""Demo Streamlit. Chạy: streamlit run app/streamlit_app.py. Người phụ trách: E (phần luật: D)."""
from __future__ import annotations



def load_models():
    """Nạp dữ liệu và huấn luyện/nạp model; dùng @st.cache_resource để không train lại mỗi lần."""
    raise NotImplementedError


def page_overview():
    """Trang tổng quan: thống kê dữ liệu và biểu đồ EDA chính."""
    raise NotImplementedError


def page_rules_explorer():
    """Trang khám phá luật: lọc theo support/confidence/lift, tìm theo tên phim, hiển thị scatter và network."""
    raise NotImplementedError


def page_recommend_by_user():
    """Chọn user_id, hiển thị lịch sử và gợi ý của từng model cạnh nhau."""
    raise NotImplementedError


def page_recommend_by_movies():
    """Người dùng chọn vài phim thích, hệ thống gợi ý bằng luật kết hợp kèm giải thích."""
    raise NotImplementedError


def page_model_comparison():
    """Hiển thị bảng và biểu đồ so sánh các model."""
    raise NotImplementedError


def main():
    """Thanh điều hướng giữa các trang."""
    raise NotImplementedError
if __name__ == "__main__":
    main()
