# Kế hoạch: Khai phá dữ liệu đánh giá phim MovieLens bằng FP-Growth và xây dựng hệ khuyến nghị

Chốt ngày 18/12/2026. Kế hoạch được thiết kế lại từ đầu, không bị ràng buộc bởi dữ liệu hay code đang có.
Code hiện tại (preprocessing, mining, recommenders) vẫn tái sử dụng khi phù hợp, nhưng phải theo giao thức dưới đây.

---

## 0. Bài toán ứng dụng

**Bối cảnh:** một dịch vụ xem/thuê phim cỡ nhỏ, ví dụ ứng dụng của một rạp phim, CLB phim hoặc nền tảng streaming mới.
Dịch vụ này có ba vấn đề mà hệ gợi ý "hộp đen" như matrix factorization xử lý kém:

1. **Người dùng mới (cold-start):** khi mới đăng ký, người dùng chưa có lịch sử. Họ chỉ chọn nhanh vài phim đã thích.
2. **Cần lý do cho gợi ý:** người dùng tin gợi ý hơn khi thấy câu "Vì bạn đã thích *Star Wars* và *Alien*".
   Nhân viên nội dung cũng cần hiểu vì sao hệ thống gợi ý một phim.
3. **Hạ tầng hạn chế:** phải trả gợi ý nhanh trên CPU thường, không có GPU, và phải cập nhật lại dễ dàng.

Luật kết hợp giải quyết đúng ba điểm này: luật dễ đọc, chỉ cần vài phim đầu vào, tra cứu nhanh.
Phần nghiên cứu (RQ1–RQ3) kiểm tra xem lợi thế đó có thật không và phải đánh đổi bao nhiêu độ chính xác.

**Các tính năng của sản phẩm, mỗi tính năng gắn với một thí nghiệm:**

| Tính năng | Người dùng thấy gì | Kỹ thuật | Kiểm chứng bằng |
|---|---|---|---|
| F1. Onboarding | Chọn 3–5 phim đã thích, nhận ngay 10 gợi ý | M2b adaptive-support + fallback | E7 (cold-start n = 1, 3, 5) |
| F2. "Vì bạn đã thích…" | Mỗi gợi ý kèm luật sinh ra nó, cùng confidence và lift | `explain()` của M2 | E8, độ phủ giải thích |
| F3. "Thường được thích cùng" | Trang chi tiết phim hiện các phim hay được thích cùng | Luật cặp A → B (M2c) | E3, E4 |
| F4. Gói phim | "Gói cuối tuần": 3–4 phim hay được thích cùng nhau | Maximal/closed itemsets (code của C) | E3 |
| F5. Gợi ý nhanh cho người dùng cũ | Trang chủ cá nhân hóa | Hybrid: luật lọc ứng viên, EASE xếp hạng (M6) | E6 (độ trễ so với chất lượng) |

**Tiêu chí sản phẩm (đo được, ghi trong báo cáo):**

- Độ trễ gợi ý: p50 và p95 trên mỗi yêu cầu, chạy trên CPU Kaggle. Mục tiêu p95 dưới 50 ms.
- **Độ phủ giải thích:** tỉ lệ gợi ý trong top-10 có ít nhất một luật giải thích được.
- Chất lượng cold-start: NDCG@10 với n = 3 phim đầu vào, so với Popularity và ItemKNN.
- Thời gian dựng lại luật khi có dữ liệu mới (offline), để chọn lịch cập nhật hằng ngày hay hằng tuần.

## 1. Ý tưởng chính

Hệ khuyến nghị dựa trên luật kết hợp có hai điểm yếu đã biết:

- Nhiều user không khớp luật nào, tức **độ phủ thấp**.
- Gợi ý **thiên về phim phổ biến**.

Đề tài trả lời ba câu hỏi:

- **RQ1. Khai phá:** FP-Growth so với Apriori về thời gian, bộ nhớ và khả năng mở rộng. Tách riêng ảnh hưởng của *thuật toán* và của *cài đặt*.
- **RQ2. Khuyến nghị:** Luật FP-Growth, bản cố định và bản **adaptive-support** (Lin và cộng sự, 2002), đứng ở đâu so với các baseline top-N mạnh, xét cả độ chính xác, độ phủ, thiên lệch phổ biến và cold-start?
- **RQ3. Tăng tốc:** Nếu dùng luật để lọc ứng viên rồi cho mô hình mạnh xếp hạng (Kannout và cộng sự, 2022), thời gian online giảm bao nhiêu và chất lượng mất bao nhiêu, khi đánh giá đúng cách?

Đóng góp: ghép các kỹ thuật trên và đánh giá dưới **cùng một giao thức chặt chẽ**. Cụ thể là không rò rỉ dữ liệu, baseline được tune, nhiều seed, kiểm định ghép cặp, đo thời gian thật. Các bài gốc thiếu những điểm này.

## 2. Bài báo tham chiếu

| Bài | Phần áp dụng | Dùng ở |
|---|---|---|
| Agrawal & Srikant, VLDB 1994; Han, Pei, Yin, SIGMOD 2000 | Apriori, FP-Growth, conditional pattern base | RQ1, M2b |
| **Lin, Alvarez, Ruiz, DMKD 6, 2002 (bài chính)** | Mỗi phim đích tự dò min_support để số luật nằm trong [r_min, r_max] | M2b |
| Osadchiy và cộng sự, ESWA 115, 2019 | Chỉ dùng luật cặp, cộng dồn điểm | M2c |
| Kannout, Nguyen, Grzegorowski, ACIIDS 2022 (arXiv 2211.08799) | Luật lọc ứng viên, mô hình khác chấm điểm | M6 |
| Mobasher và cộng sự, WIDM 2001 | Vế trái lấy từ cửa sổ w phim thích gần nhất | M6, E7 |
| Steck, WWW 2019 (EASE); Hu, Koren, Volinsky, ICDM 2008 (ALS cho dữ liệu ngầm định) | Baseline top-N mạnh | M5 |
| Cremonesi và cộng sự, RecSys 2010; Ferrari Dacrema và cộng sự, RecSys 2019 | Giao thức top-N, tune baseline công bằng | Giao thức |
| Harper & Konstan, ACM TiiS 2015 | Mô tả MovieLens | Dữ liệu |
| Leung, Chan, Chung, KBS 2008 (tùy chọn) | Luật cross-level giữa phim và thể loại | E7 mở rộng |

Trước khi code M2b, đọc phần thuật toán của Lin 2002. Có bản technical report WPI 00-13 đọc miễn phí.

## 3. Dữ liệu

**Bộ chính: MovieLens 1M**

- 6.040 user, 3.706 phim, 1 triệu rating, mỗi user có ít nhất 20 rating.
- Có timestamp, thể loại, và giới tính/tuổi/nghề nghiệp.

Lý do chọn:

- **Đủ lớn** để FP-Growth và Apriori khác nhau thật. Với 100K hay ml-latest-small, khai phá chỉ mất vài mili giây.
- Có thông tin nhân khẩu học cho E9.
- Là chuẩn phổ biến trong nghiên cứu, vẫn chạy thoải mái trên Kaggle CPU.

**Bộ phụ: MovieLens 100K**

- Chỉ dùng cho một bảng đối chiếu với Kannout 2022, cùng bộ dữ liệu với bài đó.
- Dùng thêm cho E2 ở quy mô nhỏ.

**Tiền xử lý**

- "Thích" nghĩa là rating ≥ 4. Giao dịch của mỗi user là tập phim đã thích.
- Không cắt catalog cố định theo top-N phim. Việc lọc phim hiếm do min_support đảm nhận.

## 4. Giao thức đánh giá

**Chia chính: holdout ngẫu nhiên theo user, 5 seed**

- Với mỗi user, đưa ngẫu nhiên 20% *toàn bộ* rating vào test, 80% vào train.
- Trong train, cắt tiếp 20% làm validation theo cùng cách để tune.
- Vì sao ngẫu nhiên: luật kết hợp không xét thứ tự, nên holdout ngẫu nhiên khớp với ý nghĩa của mô hình. Chạy nhiều seed cho được độ lệch chuẩn.

**Chia kiểm tra độ bền: theo thời gian, 1 lần**

- Mỗi user lấy 20% rating mới nhất làm test.
- Kết luận chính phải đứng vững với cả hai cách chia.

**Ground truth, ứng viên và user được đánh giá**

- Ground truth là phim trong test có rating ≥ 4.
- Chỉ đánh giá user có ít nhất 1 phim như vậy, và báo cáo số user này.
- Ứng viên là **mọi phim user chưa rate trong train**. Tất cả mô hình dùng chung tập này.

**Tune và chạy test**

- Tune mọi mô hình trên (train', valid) với ngân sách ngang nhau.
- Sau đó fit lại trên toàn bộ train và chạy test **một lần** cho mỗi seed.

**Không rò rỉ dữ liệu**

- Khai phá luật, tính độ phổ biến, độ tương đồng, mọi thống kê đều chỉ lấy từ train của seed đang chạy.

## 5. Mô hình

Tất cả là bài toán top-N trên dữ liệu "thích" ngầm định. Không dùng RMSE/MAE.

| Mã | Mô hình | Ghi chú |
|---|---|---|
| M0 | Random | Mốc dưới |
| M1 | Popularity | Đếm số lượt thích trong train |
| M2a | Luật FP-Growth, min_support toàn cục | Mỗi luật có vế phải là 1 phim, vế trái tối đa 2 phim (max_len = 3). Tune min_support, min_conf và cách chấm điểm |
| M2b | **Luật adaptive-support (Lin 2002)** | Mỗi phim đích t tìm s_t bằng tìm kiếm nhị phân sao cho số luật X → t nằm trong [r_min, r_max]. Cài bằng FP-Growth trên **conditional database** của t, tức các giao dịch chứa t |
| M2c | Luật cặp (Osadchiy 2019) | M2a với max_len = 2, điểm = tổng confidence |
| M3 | ItemKNN | Cosine trên ma trận nhị phân, tune k và shrinkage |
| M4 | UserKNN | Tune k |
| M5 | **EASE** (chính) và ALS ngầm định (phụ) | Baseline mạnh. EASE với 3.7k phim có nghiệm đóng, chạy nhanh |
| M6 | **Hybrid lọc rồi xếp hạng** | Luật (M2a hoặc M2b) sinh ứng viên, EASE hoặc ItemKNN chấm điểm. Biến thể: chỉ lấy vế trái trong cửa sổ w phim gần nhất (Mobasher) |
| M7 | (tùy chọn) Factorization Machine làm scorer cho M6 | Tái lập đúng FMAR |

**Cách chấm điểm luật (E4):** max hoặc sum của confidence, lift, conviction, conf × lift.

**Fallback:** user không khớp luật nào nhận gợi ý từ Popularity. Mọi bảng **báo cả hai bản**, có và không có fallback.

## 6. Độ đo

- **Xếp hạng:** Precision, Recall, NDCG, HitRate @ K = 5, 10, 20. Chỉ số chính là **NDCG@10**.
- **Độ phủ:**
  - user coverage: tỉ lệ user nhận được gợi ý từ luật mà không cần fallback;
  - catalog coverage;
  - tỉ lệ gợi ý rơi vào long tail (80% phim ít phổ biến nhất).
- **Thiên lệch:** độ phổ biến trung bình của phim được gợi ý, và novelty.
- **Hiệu năng:**
  - thời gian offline: khai phá hoặc huấn luyện;
  - độ trễ online mỗi yêu cầu: p50 và p95, đo trên toàn bộ user test (tiêu chí sản phẩm ở mục 0);
  - bộ nhớ đỉnh: dùng `tracemalloc`;
  - số ứng viên phải chấm điểm.
- **Giải thích (tiêu chí sản phẩm):**
  - độ phủ giải thích: tỉ lệ gợi ý trong top-10 có ít nhất một luật giải thích;
  - số luật trung bình đứng sau mỗi gợi ý;
  - độ dài vế trái trung bình (vế trái càng ngắn thì giải thích càng dễ đọc).
  - Với M3/M5/M6, độ phủ giải thích được tính bằng cách tra xem phim gợi ý có luật nào khớp với lịch sử user hay không.
    Cách này cho thấy hybrid giữ lại được bao nhiêu khả năng giải thích.
- **Thống kê:**
  - báo mean ± std trên 5 seed;
  - Wilcoxon signed-rank trên NDCG@10 của từng user (ghép cặp), cho từng cặp mô hình;
  - hiệu chỉnh Holm, kèm effect size.

## 7. Thí nghiệm

| Mã | Nội dung | Kết quả cần có |
|---|---|---|
| E1 | EDA: phân bố rating, long tail, độ thưa, số phim thích mỗi user, thể loại, nhân khẩu học | Bảng thống kê, 4–5 hình |
| E2 | **RQ1.** Apriori và FP-Growth của mlxtend, FP-Growth tự cài, Apriori/FP-Growth/Eclat viết bằng C (`pyfim`, nếu cài được). Thay đổi min_support, max_len và số giao dịch (10%, 25%, 50%, 100% số user). Kiểm tra mọi cài đặt cho ra cùng tập itemset | Hình min_support so với thời gian, bộ nhớ, số itemset, số luật. Hình số giao dịch so với thời gian |
| E3 | Phân tích luật: top theo lift, luật theo series/franchise, luật hiển nhiên và luật bất ngờ, luật giữa các thể loại | Bảng ví dụ, có diễn giải |
| E4 | Tune và so sánh M2a/M2b/M2c × các cách chấm điểm, trên validation | Bảng NDCG và user coverage |
| E5 | **RQ2.** So sánh chính M0–M6 trên test, 5 seed, kèm phép chia thời gian | Bảng chính, hình độ phủ so với độ chính xác, hình độ phổ biến |
| E6 | **RQ3.** Hybrid: thay đổi min_conf, r_max và w. Đo số ứng viên còn lại, tốc độ online, tổng chi phí (tính cả khai phá), khoảng cách NDCG so với cùng scorer trên toàn bộ ứng viên, số user mất hết ứng viên | Đường tốc độ so với chất lượng |
| E7 | Theo nhóm user (ít, vừa, nhiều rating). Cold-start mô phỏng: user test chỉ giữ n = 1, 3, 5, 10, 20 rating đầu tiên trong train | Đường NDCG theo n cho từng mô hình |
| E8 | Giải thích và ứng dụng: độ phủ giải thích của từng mô hình, ví dụ "Vì bạn đã thích…", ứng dụng demo có đủ F1–F5. (Tùy chọn) Khảo sát nhỏ 10–15 người: mỗi người chọn 3 phim, xem 10 gợi ý có và không có giải thích, chấm độ hợp lý và độ tin cậy theo thang 1–5 | Bảng độ phủ giải thích, ảnh chụp app, kết quả khảo sát |
| E9 | (tùy chọn) Luật riêng theo giới tính/tuổi so với luật toàn cục | Bảng so sánh |
| E10 | (tùy chọn) Đối chiếu với Kannout 2022 trên 100K: giao thức của họ so với giao thức của nhóm | Bảng cho thấy NDCG "tăng" trong bài gốc đến từ cách đánh giá |

## 8. Nguyên tắc bắt buộc

1. Khai phá và huấn luyện chỉ trên train. Tune trên validation. Test chạy một lần cho mỗi seed.
2. Cùng phép chia, cùng tập ứng viên, cùng K cho mọi mô hình. Luôn loại phim đã rate trong train.
3. Tune baseline với ngân sách bằng với mô hình luật (cùng số cấu hình thử).
4. Apriori và FP-Growth cho cùng tập itemset, nên độ chính xác gợi ý giống nhau. Hai thuật toán chỉ khác nhau về chi phí.
5. Hybrid đánh giá trên toàn bộ phim chưa xem. Tổng chi phí phải tính cả thời gian khai phá.
6. Nếu EASE/ItemKNN thắng luật, ghi trung thực. Điểm mạnh cần chứng minh của luật là khả năng giải thích, cold-start và tốc độ, không nhất thiết là độ chính xác.
7. Cố định seed, ghim phiên bản thư viện, chạy lại được từ đầu đến cuối bằng một lệnh.

## 9. Cấu trúc code

```
src/
  data.py            tải ML-1M/100K, làm sạch, ánh xạ id
  split.py           holdout ngẫu nhiên và theo thời gian, validation, cold-start subsample
  mining/
    wrappers.py      mlxtend, pyfim, đo thời gian và bộ nhớ thống nhất
    fpgrowth_scratch.py
    adaptive.py      adaptive-support theo phim đích (conditional DB + tìm nhị phân)
    rules.py         sinh luật, các độ đo, lọc, bỏ luật thừa
  recommenders/      base, random, popularity, rules (M2a/b/c), itemknn, userknn, ease, als, hybrid
  evaluation/
    metrics.py       metric@K, coverage, độ phổ biến, novelty
    protocol.py      chạy model × seed × split, lưu metric theo từng user
    stats.py         Wilcoxon, Holm, effect size
  config.py          mọi tham số và lưới tune
scripts/run_all.py   chạy toàn bộ: dữ liệu → E1 … E8 → bảng/hình
notebooks/           mỗi nhóm thí nghiệm một notebook, chỉ đọc kết quả và vẽ hình
results/             CSV (có cột seed, split, model, user_id) và figures/
tests/               test cho split (không trùng, không rò rỉ), metric (ví dụ tính tay), luật (so với mlxtend)
app/
  build_artifacts.py fit trên toàn bộ dữ liệu, lưu luật, itemset, ma trận EASE ra artifacts/*.parquet / *.npz
  streamlit_app.py   Streamlit, chỉ nạp artifacts (không train khi mở app), gồm các trang:
                     Onboarding (F1) · Trang chủ cá nhân (F5) · Chi tiết phim (F3) · Gói phim (F4) ·
                     Khám phá luật · So sánh mô hình
```

**Yêu cầu của ứng dụng:**

- Mọi gợi ý trong app đều hiện kèm luật giải thích (F2). Nếu gợi ý đến từ fallback thì ghi rõ "phổ biến".
- Có poster phim lấy từ `links` (tmdbId) nếu có mạng; nếu không thì chỉ hiện tên phim và thể loại.
- Hiện độ trễ của từng yêu cầu ngay trong app để minh họa tiêu chí sản phẩm.
- App mở được trong dưới 5 giây, vì artifacts đã được tính sẵn.

## 10. Chạy trên Kaggle

- Notebook CPU, bật Internet. Cell đầu: `git clone` repo, `pip install -r requirements.txt`, tải ML-1M từ grouplens.org.
- Thư viện: pandas, numpy, scipy, mlxtend, `implicit` (ALS), matplotlib, seaborn, `pyfim` (tùy chọn). Không cần scikit-surprise.
- Kết quả ghi theo từng (thí nghiệm, seed) vào `/kaggle/working/results/`. Phiên bị ngắt thì chạy tiếp phần còn thiếu.
- Đo thời gian: chạy các cài đặt trong cùng một phiên, lặp lại và lấy trung vị. Ghi số CPU, RAM và `pip freeze`.
- Nộp bản "Save Version (Save & Run All)".

## 11. Giai đoạn và phân công

Mỗi giai đoạn kết thúc bằng việc cả nhóm xem kết quả. Chưa đạt tiêu chí "xong khi" thì chưa sang giai đoạn sau.

| Giai đoạn | Việc | Phụ trách | Xong khi |
|---|---|---|---|
| 1. Nền | `data.py`, `split.py`, `metrics.py`, `protocol.py`, `stats.py`, M0, M1, test. E1 | A (khung đánh giá), B (dữ liệu, EDA) | Test qua. Bảng M0/M1 với 5 seed. EDA xong |
| 2. Khai phá | E2 trên ML-1M và 100K. `rules.py`. E3 | C (E2), D (luật, E3) | Hình RQ1. Đã kiểm tra mọi cài đặt cho cùng tập itemset |
| 3. Luật | M2a, M2b, M2c. E4 | D (+C cho `adaptive.py`) | Bảng E4 trên validation, đã chọn cấu hình tốt nhất |
| 4. Baseline | M3, M4, M5 (EASE, ALS), tune trên validation | E | Cấu hình tốt nhất của từng baseline |
| 5. So sánh | E5 với 5 seed và phép chia thời gian, kiểm định | A | Bảng chính và hình RQ2 |
| 6. Hybrid, phân tích, ứng dụng | M6. E6, E7, E8. Ứng dụng demo (F1–F5, `build_artifacts.py`) | D + E (M6, E6), A (E7), E + D (app, giải thích) | Đường tốc độ so với chất lượng, đường cold-start, bảng độ phủ giải thích, app đủ 5 tính năng và đạt p95 < 50 ms |
| 7. Báo cáo | Viết bài. Phần công trình liên quan theo 3 nhánh: khai phá, khuyến nghị bằng luật, luật để tăng tốc | A ghép, mọi người viết phần của mình | Báo cáo và slide |
| 8. Tùy chọn | M7 (FM), E9, E10, luật cross-level với thể loại | Ai còn thời gian | |

Chú thích code và báo cáo viết tiếng Việt. Tên biến, hàm và thư viện giữ tiếng Anh.
