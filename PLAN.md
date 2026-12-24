# Kế hoạch: Khai phá dữ liệu đánh giá phim MovieLens bằng FP-Growth và xây dựng hệ khuyến nghị

Chốt ngày 18/12/2026, cập nhật ngày 24/12/2026: thu gọn phạm vi, ghi trạng thái từng phần và xếp thứ tự việc còn lại (mục 8).

---

## 0. Bài toán ứng dụng

**Bối cảnh:** một dịch vụ xem/thuê phim cỡ nhỏ, ví dụ ứng dụng của một rạp phim, CLB phim hoặc nền tảng streaming mới.
Dịch vụ này có hai nhu cầu mà hệ gợi ý chỉ tối ưu độ chính xác chưa đáp ứng tốt:

1. **Người dùng mới (cold-start):** khi mới đăng ký, người dùng chưa có lịch sử, chỉ chọn nhanh vài phim đã thích.
2. **Cần lý do cho gợi ý:** ví dụ "Vì bạn đã thích *Star Wars* và *Alien*". Nhân viên nội dung cũng cần hiểu vì sao hệ thống gợi ý một phim.

Luật kết hợp dễ đọc và chỉ cần vài phim đầu vào. Các thí nghiệm kiểm tra lợi thế đó có thật không và phải đánh đổi bao nhiêu độ chính xác.

**Tính năng của ứng dụng demo:**

| Tính năng | Người dùng thấy gì | Kỹ thuật | Trạng thái |
|---|---|---|---|
| F1. Người dùng mới | Chọn vài phim đã thích, nhận ngay gợi ý | Luật + fallback Popularity | Xong |
| F2. "Vì bạn đã thích…" | Gợi ý của mô hình luật kèm luật sinh ra nó, confidence và lift | `explain()` | Xong |
| F3. "Thường được thích cùng" | Chọn một phim, xem các phim hay được thích cùng | Luật cặp A → B | Chưa làm (mục 8, việc 3) |
| F4. Gợi ý cho người dùng cũ | So gợi ý của các mô hình cạnh nhau | Các mô hình ở mục 5 | Xong |

## 1. Câu hỏi nghiên cứu

Hệ khuyến nghị dựa trên luật kết hợp với một min_support chung thường chỉ có luật cho phim phổ biến, nên độ phủ phim thấp.

- **RQ1. Khai phá:** FP-Growth so với Apriori và Eclat về thời gian, bộ nhớ và khả năng mở rộng. Tách ảnh hưởng của *thuật toán* và của *cài đặt*.
- **RQ2. Khuyến nghị:** luật với min_support chung, luật cặp và luật có min_support riêng cho từng phim đứng ở đâu so với các baseline mạnh, xét cả độ chính xác, độ phủ và người dùng mới?
- **RQ3. Kết hợp:** dùng luật lọc ứng viên rồi cho mô hình mạnh xếp hạng thì độ trễ giảm bao nhiêu và chất lượng mất bao nhiêu?

Đóng góp là đặt các kỹ thuật trên vào **cùng một giao thức đánh giá**: tham số chọn trên validation, nhiều seed, kiểm định ghép cặp, đo thời gian thật.

## 2. Tài liệu tham chiếu

| Bài | Phần áp dụng | Dùng ở |
|---|---|---|
| Agrawal & Srikant, VLDB 1994; Han, Pei, Yin, SIGMOD 2000 | Apriori, FP-Growth | RQ1 |
| **Lin, Alvarez, Ruiz, DMKD 6, 2002 (bài chính)** | min_support riêng cho từng phim đích | AdaptiveRule |
| Osadchiy và cộng sự, ESWA 115, 2019 | Chỉ dùng luật cặp, cộng dồn điểm | PairRule |
| Kannout, Nguyen, Grzegorowski, ACIIDS 2022 (arXiv 2211.08799) | Ý tưởng: luật lọc ứng viên, mô hình khác xếp hạng | Hybrid lọc |
| Steck, WWW 2019 | EASE | Baseline |
| Cremonesi và cộng sự, RecSys 2010; Ferrari Dacrema và cộng sự, RecSys 2019 | Đánh giá top-N, tune baseline | Giao thức |
| Harper & Konstan, ACM TiiS 2015 | Mô tả MovieLens | Dữ liệu |

## 3. Dữ liệu

**MovieLens 1M:** 6.040 user, 3.706 phim, 1 triệu rating, mỗi user có ít nhất 20 rating; có timestamp, thể loại, giới tính, nhóm tuổi và nghề nghiệp.
Đủ lớn để thấy khác biệt giữa các thuật toán khai phá, vẫn chạy được trên CPU của Kaggle. Code cũng hỗ trợ `ml-latest-small` để thử nhanh.

**Tiền xử lý**

- Lọc user có dưới 20 rating và phim có dưới 10 rating. Còn 998.428 rating, 6.034 user, 3.260 phim.
- "Thích" nghĩa là rating ≥ 4. Giao dịch của mỗi user là tập phim đã thích.
- Phần phân tích tập phổ biến và luật (notebook 02, 03) giữ 500 phim phổ biến nhất và dùng train của phép chia theo thời gian.
- Các mô hình gợi ý không cắt theo top-N phim; việc bỏ phim hiếm do min_support đảm nhận.

## 4. Giao thức đánh giá

**Chia chính: holdout ngẫu nhiên theo user, 5 seed**

- Với mỗi user, đưa ngẫu nhiên 20% *toàn bộ* rating vào test, 80% vào train.
- Trong train, cắt tiếp 20% làm validation theo cùng cách để tune.
- Luật kết hợp không xét thứ tự nên holdout ngẫu nhiên khớp với ý nghĩa của mô hình. Nhiều seed cho độ lệch chuẩn.

**Kiểm tra độ vững: chia theo thời gian, 1 lần.** Mỗi user lấy 20% rating mới nhất làm test.

**Ground truth, ứng viên và user được đánh giá**

- Ground truth là phim trong test có rating ≥ 4. Chỉ đánh giá user có ít nhất 1 phim như vậy.
- Ứng viên là **mọi phim user chưa rate trong train**, dùng chung cho mọi mô hình.

**Tune và chạy test**

- Tune một lần trên validation của seed đầu, theo NDCG@10, lưới trong `config.TUNE_GRID`; dùng chung tham số cho mọi lượt.
- Mỗi lượt fit lại trên toàn bộ train và đánh giá **một lần** trên test.
- Hạn chế: một phần test của các seed khác có mặt trong dữ liệu đã dùng để tune. Tùy chọn `--tune-per-seed` tune riêng cho từng lượt.

**Không rò rỉ dữ liệu:** luật, độ phổ biến và độ tương đồng chỉ tính từ train của lượt đang chạy.

## 5. Mô hình

Bài toán là gợi ý top-N. Các mô hình dùng dữ liệu "thích" (rating ≥ 4); riêng SVD dùng giá trị rating.

| Mô hình | Ghi chú | Trạng thái |
|---|---|---|
| Random, Popularity | Mốc so sánh; Popularity đếm số lượt thích trong train | Xong |
| AssocRule | Một min_support chung, vế phải 1 phim, vế trái tối đa 2 phim. Báo cả bản có và không có fallback | Xong |
| PairRule | Chỉ luật A → B | Xong |
| **AdaptiveRule** | Mỗi phim đích có min_support riêng, giới hạn số luật mỗi phim. Bài gốc dò ngưỡng bằng khai phá lặp lại, ở đây đếm một lần rồi suy ra ngưỡng | Xong |
| ItemCF, UserCF, SVD, EASE | Baseline, EASE là baseline mạnh nhất | Xong |
| Hybrid trộn | Trộn điểm AssocRule và SVD | Xong |
| Hybrid lọc | AssocRule sinh ứng viên, ItemCF hoặc EASE xếp hạng | Xong |
| Hybrid lọc bằng AdaptiveRule | AdaptiveRule sinh ứng viên, EASE xếp hạng | Đã có code, chờ kết quả Kaggle |

**Điểm của luật:** confidence hoặc confidence × lift, gộp bằng max hoặc sum, chọn trên validation.

## 6. Độ đo

- **Xếp hạng:** Precision, Recall, NDCG, HitRate, MAP @ K = 5, 10, 20. Chỉ số chính là **NDCG@10**.
- **Độ phủ và thiên lệch:** tỉ lệ user có gợi ý từ luật, tỉ lệ phim được gợi ý (coverage), tỉ lệ gợi ý thuộc long tail (80% phim ít phổ biến nhất), novelty.
- **Hiệu năng:** thời gian khai phá hoặc huấn luyện, độ trễ gợi ý p50 và p95, bộ nhớ đỉnh khi khai phá (`tracemalloc`), số ứng viên phải xếp hạng.
- **Giải thích:** tỉ lệ gợi ý trong top-10 có ít nhất một luật khớp với lịch sử user, số luật trung bình, độ dài vế trái.
- **Thống kê:** mean ± std qua 5 seed; Wilcoxon ghép cặp theo user trên NDCG@10 giữa AssocRule và từng mô hình khác, hiệu chỉnh Holm, kèm effect size.

## 7. Thí nghiệm

| Mã | Nội dung | Nơi thực hiện | Trạng thái |
|---|---|---|---|
| E1 | EDA: phân bố rating, long tail, độ thưa, thể loại, thời gian | Notebook 01 | Xong |
| E2a | RQ1: Apriori, FP-Growth, Eclat theo min_support; kiểm tra cùng tập phổ biến | Notebook 02 | Xong |
| E2b | RQ1: thời gian và bộ nhớ theo số giao dịch | Notebook 02 | Xong |
| E3 | Phân tích luật: lift, luật cùng series, luật ít hiển nhiên, độ nhạy với ngưỡng | Notebook 03 | Xong |
| E4 | Tune các mô hình luật và cách chấm điểm trên validation | `run_eval.py` | Xong |
| E5 | RQ2: so sánh các mô hình, 5 seed và chia theo thời gian | Notebook 04 | Xong |
| E6 | RQ3: Hybrid lọc rồi xếp hạng, độ trễ và chất lượng | Notebook 04 | Xong với AssocRule; bản AdaptiveRule đã có code, chờ kết quả Kaggle |
| E7 | Theo nhóm user và mô phỏng người dùng mới (1, 3, 5, 10 phim) | Notebook 04 | Xong |
| E8 | Độ phủ giải thích, ví dụ "Vì bạn đã thích…", ứng dụng demo | Notebook 04, app | Xong, trừ F3 |
| E9 | Luật theo giới tính và nhóm tuổi | Notebook 03 | Việc 4 |

## 8. Việc còn lại, theo thứ tự

**Việc 1. Đo thời gian theo số giao dịch (E2b, phụ trách C). Đã xong.**
Giữ min_support, thay đổi số user (10%, 25%, 50%, 100%). So Apriori, FP-Growth, Eclat về thời gian, bộ nhớ, số tập phổ biến.
Xong khi: có bảng, hình và nhận xét trong notebook 02.

**Việc 2. Hybrid lọc bằng AdaptiveRule (E6, phụ trách A + D). Đã có code, chờ kết quả Kaggle.**
Thêm một mô hình vào `run_eval.py`, cùng giao thức ở mục 4. So với EASE và bản lọc bằng AssocRule về NDCG@10, số ứng viên và độ trễ.
Xong khi: notebook 04 chạy lại đủ 5 seed và kết luận được cập nhật.

**Việc 3. "Thường được thích cùng" trong app (F3, phụ trách E).**
Chọn một phim, hiện các phim có luật cặp mạnh nhất kèm confidence và lift.
Xong khi: app chạy với ML-1M không lỗi.

**Việc 4. Luật theo giới tính và nhóm tuổi (E9, phụ trách D, làm nếu còn thời gian).**
Khai phá riêng từng nhóm với cùng ngưỡng tương đối, so với luật toàn cục: luật chung, luật chỉ có ở một nhóm, chênh lệch confidence.
Luôn báo số user của mỗi nhóm; nhóm nhỏ dễ sinh luật ngẫu nhiên. Đây là phân tích mô tả, không đưa giới tính hay tuổi vào mô hình gợi ý.
Xong khi: có bảng so sánh và nhận xét trong notebook 03.

**Việc 5. Báo cáo và slide (A ghép, mỗi người viết phần của mình).** Theo `reports/report_outline.md`.

## 9. Nguyên tắc

1. Khai phá và huấn luyện chỉ trên train. Tune trên validation. Test chạy một lần cho mỗi seed.
2. Cùng phép chia, cùng tập ứng viên, cùng K cho mọi mô hình. Luôn loại phim đã rate trong train.
3. Apriori, FP-Growth và Eclat cho cùng tập phổ biến, nên chỉ khác nhau về chi phí, không khác về chất lượng gợi ý.
4. Ghi trung thực khi baseline tốt hơn luật. Lợi thế cần chứng minh của luật là giải thích được và dùng được cho người dùng mới.
5. Cố định seed; mọi kết quả tạo lại được bằng script trong `scripts/`.

## 10. Cấu trúc và cách chạy

- `src/`: xử lý dữ liệu, khai phá, luật, đánh giá, hình vẽ; `src/recommenders/`: các mô hình gợi ý.
- `scripts/run_*.py`: chạy từng giai đoạn. `notebooks/`: bốn notebook phân tích, mỗi notebook chạy độc lập trên Kaggle (CPU, bật Internet).
- `app/streamlit_app.py`: demo. `tests/`: kiểm thử. `reports/`: bảng, hình và dàn ý báo cáo.

Lệnh chạy, cách dùng Kaggle và phân công chi tiết xem `README.md`.

Chú thích code và báo cáo viết tiếng Việt. Tên biến, hàm và thư viện giữ tiếng Anh.
