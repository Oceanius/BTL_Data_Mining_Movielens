# MovieLens Mining: Luật kết hợp, FP-Growth và Hệ khuyến nghị

Đồ án môn Data Mining (nhóm 5 người). Phân tích MovieLens bằng khai phá tập phổ biến, luật kết hợp và xây dựng hệ khuyến nghị.

## Cài đặt
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Tải `ml-latest-small` từ https://grouplens.org/datasets/movielens/ và giải nén vào `data/raw/ml-latest-small/`.

## Quy trình chạy
```bash
make preprocess   # bước 1-3: làm sạch, chia train/test
make eda          # bước 2: EDA
make mining       # bước 4-5: transactions, Apriori/FP-Growth/Eclat, benchmark
make rules        # bước 6: luật kết hợp
make eval         # bước 7-8: recommender và đánh giá
make app          # demo Streamlit
make test         # pytest
```

## Cấu trúc
```
data/            dữ liệu (raw không commit)
notebooks/       01_eda, 02_frequent_itemsets, 03_association_rules, 04_recommender_eval
src/             config, utils, data_loader, preprocessing, eda, transactions, mining,
                 fpgrowth_scratch, rules, evaluation, visualization, recommenders/
scripts/         run_*.py: chạy từng giai đoạn
app/             streamlit_app.py
tests/           pytest
reports/         figures/, results/, report_outline.md
```

## Phân công
| Thành viên | Vai trò | File chính |
|---|---|---|
| A (nhóm trưởng) | Hạ tầng + đánh giá | config, utils, recommenders/base, evaluation, split dữ liệu, ghép báo cáo |
| B | Dữ liệu + EDA | data_loader, preprocessing, eda, notebook 01 |
| C | Tập phổ biến | transactions, mining, fpgrowth_scratch, notebook 02 |
| D | Luật + rule-based | rules, assoc_rule, hybrid, notebook 03 |
| E | Baseline + demo | popularity, item_cf, user_cf, svd_mf, streamlit_app |

Quy ước làm việc xem `CONTRIBUTING.md`. Dàn ý báo cáo xem `reports/report_outline.md`.
