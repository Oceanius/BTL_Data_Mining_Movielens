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

## Chạy notebook trên Kaggle
Mỗi notebook trong `notebooks/` chạy độc lập: import từng file vào Kaggle (File → Import Notebook),
bật **Settings → Internet = On**, rồi **Run All**.

Cell đầu của mỗi notebook clone repo (nhánh `main`) vào `/kaggle/working/BTL_Data_Mining_Movielens`, rồi gọi
`prepare()` trong `src/notebook_setup.py` để:
- cài `mlxtend` nếu thiếu (`--no-deps`, giữ nguyên numpy/scipy của Kaggle);
- lấy dữ liệu thô: từ Kaggle Dataset nếu có gắn MovieLens vào notebook, nếu không thì tải từ GroupLens;
- chạy các bước notebook cần mà chưa có kết quả:

| Notebook | Bước chạy trước |
|---|---|
| 01_eda | không có, chỉ cần dữ liệu thô |
| 02_frequent_itemsets | `run_preprocess`, `run_mining --reuse-benchmark` (đo lại benchmark: `RERUN_BENCHMARK = True`) |
| 03_association_rules | `run_preprocess` |
| 04_recommender_eval | `run_preprocess`, rồi `run_eval` nếu chưa có kết quả (`RUN_EVAL = "auto"`) |

Kết quả nằm ở `/kaggle/working/reports`, tải về từ tab Output. Đổi bộ dữ liệu bằng biến `DATASET` trong cell đầu.
Code phải được merge vào nhánh `main` trên GitHub thì Kaggle mới clone được bản mới (hoặc sửa biến `BRANCH`).

## Quy trình chạy
```bash
python scripts/run_preprocess.py   # bước 1-3: làm sạch, lọc, lưu dữ liệu đã xử lý
python scripts/run_eda.py          # bước 2: EDA
python scripts/run_mining.py       # bước 4-5: transactions, Apriori/FP-Growth/Eclat, benchmark
python scripts/run_rules.py        # bước 6: luật kết hợp
python scripts/run_eval.py         # bước 7-8: 5 seed + chia thời gian (--quick để thử nhanh)
streamlit run app/streamlit_app.py # demo
python -m pytest                   # test
```

**Giao thức đánh giá** (`run_eval.py`, xem PLAN.md mục 4):
- Chia chính: holdout ngẫu nhiên 20% rating của mỗi user, lặp với 5 seed (`config.SEEDS`), báo mean ± std.
- Kiểm tra độ vững: thêm một lượt chia theo thời gian (20% rating mới nhất của mỗi user).
- Tune một lần trên validation cắt từ train của seed đầu, theo NDCG@10 (lưới trong `config.TUNE_GRID`),
  dùng chung tham số cho mọi lượt; mỗi lượt fit lại trên train và đánh giá một lần trên test.
- Popularity, các model luật, ItemCF, UserCF và EASE cùng dùng dữ liệu "thích" (rating ≥ 4); SVD dùng giá trị rating.
  RMSE/MAE vì vậy chỉ có ở SVD.
- Tùy chọn: `--no-cold-start`, `--seeds 42 43` (chỉ chạy vài seed), `--no-temporal`, `--tune-per-seed`, `--fresh`, `--rating-metrics`.
- Kết quả từng lượt lưu ngay trong `reports/results/runs/`, chạy lại sẽ bỏ qua lượt đã xong (hữu ích khi phiên Kaggle bị ngắt).

**Model được so sánh:** Random, Popularity (số lượt thích), AssocRule (có/không fallback), PairRule (chỉ luật A → B),
AdaptiveRule (min_support riêng cho từng phim đích, theo Lin 2002), ItemCF, UserCF, SVD, EASE,
Hybrid trộn luật + SVD, Hybrid luật lọc rồi ItemCF hoặc EASE xếp hạng (ứng viên từ AssocRule hoặc AdaptiveRule).

Khai phá trong `run_eval.py` dùng `run_fpgrowth_projected`: cùng tập luật với FP-Growth của mlxtend (có test đối chiếu)
nhưng lưu cơ sở dữ liệu điều kiện bằng ma trận thay cho FP-tree, nên nhanh hơn nhiều trên ml-1m.

Kết quả trong `reports/results/`:
`model_comparison.csv` (mean + cột `*_std` qua 5 seed), `model_comparison_runs.csv` (từng lượt),
`model_comparison_temporal.csv`, `per_user_metrics.parquet`, `significance_tests.csv` (Wilcoxon trên
NDCG trung bình qua seed của từng user + Holm), `significance_by_run.csv`, `user_group_metrics.csv`,
`cold_start_simulation.csv` (người dùng mới chỉ có 1, 3, 5, 10 phim), `explanation_coverage.csv`, `explanation_examples.csv`, `tuning_results.csv`, `best_params.csv`.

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
| D | Luật + rule-based | rules, assoc_rule (cố định, cặp, adaptive), hybrid, notebook 03 |
| E | Baseline + demo | random_rec, popularity, item_cf, user_cf, svd_mf, ease, streamlit_app |

Dàn ý báo cáo xem `reports/report_outline.md`.
