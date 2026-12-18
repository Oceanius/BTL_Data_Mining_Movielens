# MovieLens Mining: Luật kết hợp, FP-Growth và Hệ khuyến nghị

Đồ án môn Data Mining (nhóm 5 người). Phân tích MovieLens bằng khai phá tập phổ biến, luật kết hợp và xây dựng hệ khuyến nghị.

## Cài đặt
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## Dữ liệu
Hỗ trợ hai bộ, chọn bằng biến môi trường `MOVIELENS_DATASET` (mặc định `ml-1m`):

| Bộ | Quy mô | Thư mục |
|---|---|---|
| `ml-1m` (mặc định) | 6.040 user, ~3.700 phim, 1 triệu rating, có giới tính/tuổi/nghề | `data/raw/ml-1m/` (`ratings.dat`, `movies.dat`, `users.dat`) |
| `ml-latest-small` | 610 user, ~9.700 phim, ~100 nghìn rating | `data/raw/ml-latest-small/` (`ratings.csv`, `movies.csv`, ...) |

```bash
python scripts/download_data.py                    # tải bộ đang chọn từ GroupLens
MOVIELENS_DATASET=ml-latest-small python scripts/download_data.py ml-latest-small
```
Trên Windows PowerShell: `$env:MOVIELENS_DATASET = "ml-latest-small"`.
Dữ liệu đã xử lý được lưu riêng theo bộ ở `data/processed/<bộ>/`.
Đổi nơi lưu kết quả bằng `MOVIELENS_REPORTS_DIR` (vd trên Kaggle: `/kaggle/working/reports`).

## Quy trình chạy
```bash
python scripts/run_preprocess.py   # bước 1-3: làm sạch, lọc, chia train/test theo thời gian
python scripts/run_eda.py          # bước 2: EDA
python scripts/run_mining.py       # bước 4-5: transactions, Apriori/FP-Growth/Eclat, benchmark
python scripts/run_rules.py        # bước 6: luật kết hợp
python scripts/run_eval.py         # bước 7-8: tune trên validation, đánh giá trên test (--quick để thử nhanh)
streamlit run app/streamlit_app.py # demo
python -m pytest                   # test
```

`run_eval.py` cắt validation từ train, tune mọi model theo NDCG@10 (lưới trong `config.TUNE_GRID`),
fit lại trên toàn bộ train rồi đánh giá một lần trên test. Kết quả trong `reports/results/`:
`model_comparison.csv`, `per_user_metrics.csv`, `significance_tests.csv` (Wilcoxon + Holm),
`user_group_metrics.csv`, `explanation_examples.csv`, `tuning_results.csv`, `best_params.csv`.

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
| E | Baseline + demo | random_rec, popularity, item_cf, user_cf, svd_mf, streamlit_app |

Dàn ý báo cáo xem `reports/report_outline.md`.
