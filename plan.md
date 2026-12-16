# Plan đề tài: Cảnh báo sớm sinh viên có nguy cơ bỏ học và ưu tiên tư vấn (UCI Student Dropout, 1 file)

**Tên đề tài (tiếng Anh, để đăng ký):**
Data-Driven Decision Support for Student Retention Advising: Early Dropout Risk Prediction and Value-Based Prioritisation of Academic Advising using the UCI Predict Students' Dropout and Academic Success Dataset

**Câu hỏi quản trị:** Hết học kỳ 1, phòng tư vấn học tập chỉ gặp được K sinh viên trong học kỳ 2. Nên mời ai trước để giữ được nhiều sinh viên nhất, ưu tiên những sinh viên mà trường mất nhiều nhất nếu họ bỏ học?

**Người ra quyết định:** trưởng phòng công tác sinh viên hoặc phòng tư vấn học tập (student success / academic advising manager).

**Vì sao là bài toán bán cấu trúc:** mô hình chỉ cho biết ai có nguy cơ cao. Người quản lý vẫn phải cân nhắc hoàn cảnh riêng của sinh viên, loại hỗ trợ phù hợp (học vụ, tài chính hay tâm lý), số giờ của tư vấn viên và sự công bằng giữa các nhóm.

> Trong file này, phần nào có **[NÂNG CAO – tuỳ chọn]** thì bản basic không cần làm.
> Các con số ghi "theo trí nhớ, kiểm lại" là mình chưa kiểm trên file thật, bạn đếm lại trong EDA.

---

## 0. Đề tài này giống pipeline churn như thế nào

| Đề tài churn | Đề tài này |
|---|---|
| Khách hàng | Một sinh viên |
| Churn = 1 | **Dropout** = 1 |
| Feature hành vi | Kết quả học kỳ 1 (số môn đăng ký, số môn qua, điểm TB), tình trạng học phí, học bổng |
| Giá trị khách hàng (CLV) | **Khối lượng học đăng ký ở HK1** (`Curricular units 1st sem (enrolled)`), đại diện cho học phí và tiến độ bị mất nếu bỏ học |
| Ma trận value × risk | Ma trận **khối lượng học × P(dropout)** |
| Ngân sách giữ chân có hạn | **K buổi tư vấn** trong học kỳ 2 |
| Chọn khách để chăm sóc | Chọn **top‑K sinh viên** để mời tư vấn trước |

Mức độ phức tạp **gần nhất với repo fraud** trong các phương án: **một file CSV**, một bài phân loại nhị phân, chia stratified 60/20/20, 3 mô hình cơ bản, chọn threshold trên validation, chạy test một lần. Phần thêm vào là bước ra quyết định (ma trận và top‑K) và dashboard, vì môn học yêu cầu DSS.

---

## Dữ liệu

- **Nguồn:** [UCI: Predict Students' Dropout and Academic Success (id 697)](https://archive.ics.uci.edu/dataset/697), file `data.csv` 520,7 KB, giấy phép CC BY 4.0.
- **Link tải zip:** https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip
- **Quy mô:** 4.424 sinh viên, 36 feature và 1 cột `Target`.
- **Bối cảnh** (theo trí nhớ, kiểm lại trên trang UCI): sinh viên đại học của một trường bách khoa ở Bồ Đào Nha, nhiều ngành, nhập học từ 2008/09 đến 2018/19.
- **Lưu ý khi đọc:** file dùng dấu `;` làm phân cách, nên đọc bằng `pd.read_csv("data.csv", sep=";")`. Một số tên cột có dấu cách thừa hoặc tab, nên chạy `df.columns = df.columns.str.strip()`.

**Các nhóm cột** (theo trí nhớ, đối chiếu với file):

| Nhóm | Ví dụ cột | Biết lúc nào |
|---|---|---|
| Lúc nhập học | `Marital status`, `Application mode`, `Course`, `Daytime/evening attendance`, `Previous qualification (grade)`, `Admission grade`, `Age at enrollment`, `Gender`, `International`, nghề và học vấn của bố mẹ | Ngày nhập học |
| Tài chính | `Debtor`, `Tuition fees up to date`, `Scholarship holder` | Không rõ thời điểm ghi (xem Rủi ro) |
| Học kỳ 1 | `Curricular units 1st sem (credited / enrolled / evaluations / approved / grade / without evaluations)` | Hết HK1 |
| Học kỳ 2 | `Curricular units 2nd sem (...)` tương tự | Hết HK2 |
| Kinh tế vĩ mô | `Unemployment rate`, `Inflation rate`, `GDP` | Lúc nhập học |
| Target | `Dropout`, `Enrolled`, `Graduate` | Cuối khoá |

Các cột phân loại (`Course`, `Application mode`, nghề bố mẹ…) đã được mã hoá thành số. Bảng giải nghĩa mã có trên trang UCI và trong bài báo gốc.

---

## Bước 1: Tiền xử lý và EDA

**Quyết định thiết kế quan trọng nhất: thời điểm dự đoán = hết học kỳ 1.**
Ta đứng ở cuối HK1 và chỉ dùng thông tin **lúc nhập học, tài chính và HK1**. **Không dùng cột HK2**, vì HK2 chưa xảy ra lúc ra quyết định. Nếu dùng thì kết quả đẹp nhưng không còn là "cảnh báo sớm".

**Việc cần làm**
1. Đọc file (`sep=";"`), làm sạch tên cột, kiểm tra dòng trùng và giá trị thiếu. Theo trí nhớ thì file không có giá trị thiếu, bạn kiểm lại.
2. **Target:** `dropout = 1` nếu `Target == "Dropout"`, bằng 0 nếu `"Graduate"`.
3. **Bỏ nhóm `Enrolled`** (sinh viên vẫn đang học lúc thu dữ liệu): ta chưa biết họ sẽ tốt nghiệp hay bỏ học, nên gán nhãn nào cũng sai. Ghi số dòng bị bỏ vào báo cáo. Theo trí nhớ, Dropout khoảng 1.421, Enrolled khoảng 794 và Graduate khoảng 2.209, nên còn khoảng 3.630 dòng, tỉ lệ dropout khoảng 39%.
4. Bỏ các cột HK2 (giữ riêng để dùng ở kịch bản Bước 7).
5. Feature HK1 bổ sung (đơn giản):
   - `pass_rate_1` = `approved_1st / enrolled_1st` (bằng 0 nếu enrolled = 0)
   - `failed_units_1` = `enrolled_1st - approved_1st`
   - `no_eval_1` = 1 nếu `evaluations_1st == 0` (không đi thi môn nào)
6. Cột phân loại có nhiều mã (`Course`, `Application mode`, nghề bố mẹ): gom các mã hiếm (dưới khoảng 1%) vào nhóm "Other" trước khi one-hot.

**EDA (biểu đồ nên có)**
- Tỉ lệ dropout theo `Course`, `Daytime/evening attendance`, `Scholarship holder`, `Debtor`, `Tuition fees up to date`, nhóm tuổi nhập học.
- Phân phối `pass_rate_1` và điểm TB HK1, tách nhóm dropout và graduate. Đây là biểu đồ "đinh": sinh viên bỏ học thường trượt nhiều ngay HK1.
- Phân phối `Curricular units 1st sem (enrolled)`, tức "giá trị".
- Ma trận tương quan của các biến số.

**Lưu ý đạo đức:** `Gender`, `Nacionality`, `International`, `Marital status` là thông tin nhạy cảm. Bản basic có thể **không dùng làm feature** mà chỉ dùng để kiểm tra thiên lệch. Ghi rõ lựa chọn.

**Đầu ra:** `01_clean_eda.ipynb`, file `data/clean.csv`.

---

## Bước 2: Feature engineering

Dữ liệu chỉ có một file và đã ở dạng một dòng mỗi sinh viên, nên bước này **nhẹ hơn nhiều** so với OULAD:
- Các feature HK1 ở Bước 1 (`pass_rate_1`, `failed_units_1`, `no_eval_1`).
- `financial_issue` = 1 nếu `Debtor == 1` hoặc `Tuition fees up to date == 0`.
- `age_group`: ≤ 20, 21 đến 25, trên 25.
- One-hot cho cột phân loại, chuẩn hoá biến số. Làm **trong `Pipeline`** để không leakage khi CV, giống repo fraud.

**[NÂNG CAO – tuỳ chọn]** target encoding cho `Course`; tương tác giữa `financial_issue` và `pass_rate_1`.

**Đầu ra:** `02_features.ipynb`.

---

## Bước 3: Phân nhóm (segmentation)

Bản basic dùng quy tắc, không cần clustering.

**Nhóm học tập** theo `pass_rate_1`:
- Tốt: ≥ 0,8
- Trung bình: 0,4 đến dưới 0,8
- Yếu: dưới 0,4 hoặc không đi thi

**Nhóm tài chính:**
- Có vấn đề: `financial_issue = 1`
- Ổn: còn lại

Ghép lại thành 6 nhóm (học tập × tài chính). Mô tả từng nhóm: số sinh viên, tỉ lệ dropout. Phân nhóm này cũng cho biết **loại hỗ trợ** phù hợp: học yếu thì cần gia sư hoặc cố vấn học tập, có vấn đề tài chính thì cần học bổng hoặc giãn học phí.

**Nhóm giá trị** theo `Curricular units 1st sem (enrolled)`: cao, trung bình, thấp. Chọn mốc theo phân vị trong EDA.

**[NÂNG CAO – tuỳ chọn]** K-means trên các feature đã chuẩn hoá, chọn k bằng elbow hoặc silhouette, rồi đặt tên cụm.

**Đầu ra:** `03_segments.ipynb`.

---

## Bước 4: Mô hình dự đoán P(dropout)

**Chia dữ liệu giống repo fraud:** stratified 60/20/20 thành train, validation và test với `random_state` cố định. Dữ liệu không có cột năm nhập học, nên không chia theo thời gian được. Ghi điều này vào phần hạn chế.

**Mô hình** (scikit-learn, trong `Pipeline` có `StandardScaler` và `OneHotEncoder`):
1. `DummyClassifier` để làm mốc.
2. **Logistic Regression**: dễ giải thích nhất. Hệ số âm của `pass_rate_1` nghĩa là qua nhiều môn thì ít nguy cơ.
3. **Decision Tree** (`max_depth` 3 đến 5, để vẽ cây vào báo cáo, ví dụ "qua dưới 40% số môn HK1 và nợ học phí thì nguy cơ rất cao").
4. **Random Forest**.

**Chọn mô hình:** 5-fold stratified CV trên tập train, tiêu chí chính **ROC-AUC** (lớp khá cân bằng, khoảng 39% dropout), kèm PR-AUC. Tune nhỏ bằng `GridSearchCV`.

**[NÂNG CAO – tuỳ chọn]**
- Giữ cả 3 lớp (Dropout / Enrolled / Graduate) và làm phân loại đa lớp.
- XGBoost hoặc LightGBM, SHAP.
- Calibration.

**Đầu ra:** `04_models.ipynb`, `models/best_model.joblib`, bảng so sánh mô hình.

---

## Bước 5: Đánh giá

**Chỉ số mô hình** (validation để chọn, test chạy **một lần**)
- ROC-AUC, PR-AUC, ma trận nhầm lẫn.
- **Recall của nhóm dropout** quan trọng hơn precision: bỏ sót một sinh viên sắp bỏ học tệ hơn mời nhầm một sinh viên ổn.
- Chọn threshold trên validation: threshold có F1 cao nhất, hoặc threshold đạt recall ≥ 80%. Khoá lại rồi mới chạy test.

**Chỉ số quản trị**
- **Precision@K**: trong K sinh viên xếp đầu, bao nhiêu % thực sự dropout.
- **Lift@K** = Precision@K / tỉ lệ dropout chung.
- **Units@K**: tổng số môn đăng ký HK1 của những sinh viên dropout nằm trong top‑K, tức "giá trị nhắm trúng".
- So sánh với **cách làm hiện tại (baseline)**, cùng K:
  - B1 Ngẫu nhiên.
  - B2 Trượt nhiều môn HK1 nhất mời trước.
  - B3 Nợ học phí mời trước, sau đó xếp theo số môn trượt.

Tập test có khoảng 726 sinh viên (20% của khoảng 3.630). Thử K = 50, 100, 150.

**Đầu ra:** `05_evaluation.ipynb`, bảng mô hình, ROC/PR curve, biểu đồ Precision@K theo K (mô hình so với 3 baseline).

---

## Bước 6: Ra quyết định (ma trận ưu tiên và top‑K)

**6a. Ma trận giá trị × rủi ro** (giống churn)

|  | P(dropout) thấp | P(dropout) cao |
|---|---|---|
| **Khối lượng học cao** | Theo dõi: email nhắc, mời workshop | **Mời tư vấn 1-1 ngay** |
| **Khối lượng học thấp** | Không cần can thiệp | Hỗ trợ nhóm (lớp phụ đạo, email) |

Ranh giới P cao/thấp là threshold ở Bước 5, ranh giới giá trị là mốc ở Bước 3.

**6b. Điểm ưu tiên và top‑K**

```
priority_score = P(dropout) × units_enrolled_1st_sem
```

Sắp xếp giảm dần, lấy K người đầu. Không cần solver: khi mọi buổi tư vấn tốn như nhau thì knapsack chỉ là sắp xếp. K mặc định = số tư vấn viên × số buổi mỗi người trong học kỳ. Đây là **giả định**, nên để thành thanh trượt trên dashboard.

Gắn thêm **loại hỗ trợ gợi ý** từ phân nhóm ở Bước 3 (học tập / tài chính / cả hai) vào từng sinh viên trong danh sách.

**Giới hạn phải nói rõ:** dữ liệu không có thông tin "đã tư vấn hay chưa", nên **không đo được** tư vấn có giữ được sinh viên hay không. Ta chỉ đo được danh sách có **nhắm đúng người** hay không.

**[NÂNG CAO – tuỳ chọn]**
- Giả định tỉ lệ giữ được s (ví dụ 20%) và học phí mỗi môn, rồi tính "học phí giữ lại kỳ vọng". Mọi con số đều là giả định, phải có phân tích độ nhạy.
- Hai loại nguồn lực (giờ tư vấn học tập và quỹ hỗ trợ tài chính) với giới hạn riêng, giải bằng PuLP.

**Đầu ra:** `06_decision.ipynb`.

---

## Bước 7: Kịch bản (what-if)

Bản basic có 3 kịch bản:
1. **Thời điểm cảnh báo:** chạy lại mô hình với 3 bộ feature:
   - (a) chỉ thông tin lúc nhập học
   - (b) thêm HK1, là phương án chính
   - (c) thêm HK2
   Cảnh báo càng sớm thì càng còn thời gian can thiệp nhưng mô hình kém chính xác hơn. Vẽ ROC-AUC theo 3 mốc. Đây là đánh đổi quản trị đáng nói nhất.
2. **Thay đổi K:** số sinh viên dropout nhắm trúng thay đổi thế nào?
3. **Xếp theo P hay theo P × khối lượng học:** danh sách thay đổi bao nhiêu?

**[NÂNG CAO – tuỳ chọn]** kiểm tra công bằng (recall theo giới tính, tuổi, quốc tịch); bootstrap khoảng tin cậy cho Precision@K.

**Đầu ra:** `07_scenarios.ipynb`.

---

## Bước 8: Dashboard DSS (Streamlit)

App chỉ đọc mô hình và kết quả đã lưu, không train lại.

| Trang | Nội dung | Người quản lý làm gì |
|---|---|---|
| 1. Tổng quan | Tỉ lệ dropout theo ngành, học bổng, học phí; 6 nhóm học tập × tài chính | Hiểu tình hình |
| 2. Danh sách tư vấn | Thanh trượt K, lọc theo ngành, chọn xếp theo P hay P × khối lượng; bảng top‑K kèm loại hỗ trợ gợi ý; ma trận giá trị × rủi ro | **Ra quyết định**: mời ai, hỗ trợ kiểu gì |
| 3. Hồ sơ sinh viên | Chọn một sinh viên: kết quả HK1, tài chính, P(dropout), lý do chính (hệ số LR hoặc nhánh cây) | Xem lại từng trường hợp |
| 4. Hiệu quả mô hình | Bảng mô hình, Precision@K so với baseline, kết quả 3 mốc thời gian | Tin hay không tin mô hình |

**[NÂNG CAO – tuỳ chọn]** trang "thử một sinh viên": nhập tay kết quả HK1 và tài chính để xem P(dropout) thay đổi, ví dụ "nếu được giãn học phí thì sao".

---

## Cấu trúc thư mục gợi ý

```
student-dropout-dss/
├── data/              # data.csv gốc + clean.csv
├── notebooks/
│   ├── 01_clean_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_segments.ipynb
│   ├── 04_models.ipynb
│   ├── 05_evaluation.ipynb
│   ├── 06_decision.ipynb
│   └── 07_scenarios.ipynb
├── models/
├── results/           # bảng CSV, hình
├── app/               # Streamlit
├── requirements.txt   # pandas, scikit-learn, matplotlib, seaborn, streamlit, joblib
└── README.md
```

---

## Lịch gợi ý (ước lượng, chỉnh theo deadline)

| Tuần | Việc |
|---|---|
| 1 | Bước 1, 2, 3: đọc file, EDA, feature, phân nhóm |
| 2 | Bước 4, 5: 3 mô hình, threshold, đánh giá test |
| 3 | Bước 6, 7: ma trận, top‑K, baseline, kịch bản thời điểm |
| 4 | Bước 8: dashboard, báo cáo, slide |

Dữ liệu nhỏ nên mọi bước chạy trong vài giây. Có thể làm nhanh hơn lịch trên.

---

## Rủi ro và cách xử lý

| Rủi ro | Hậu quả | Cách xử lý |
|---|---|---|
| Dùng cột HK2 trong mô hình chính | Không còn là cảnh báo sớm, kết quả đẹp giả | Bỏ HK2, chỉ dùng HK2 ở kịch bản (c) |
| Không rõ `Debtor` và `Tuition fees up to date` được ghi lúc nào | Có thể là thông tin của tương lai | Ghi là giả định; chạy thêm một bản không có 2 cột này và so sánh |
| Bỏ nhóm Enrolled | Mẫu nhỏ hơn, có thể lệch | Ghi rõ; phần đa lớp để ở mục nâng cao |
| Dữ liệu nhỏ (khoảng 3.600 dòng) | Kết quả test dao động | Báo cáo kèm điểm CV (trung bình ± độ lệch chuẩn) |
| Không có năm nhập học, chia ngẫu nhiên | Không kiểm được mô hình có dùng được cho khoá sau không | Ghi vào hạn chế |
| Không có dữ liệu can thiệp | Không chứng minh được giữ được bao nhiêu | Chỉ đánh giá khả năng nhắm đúng |
| Bị coi là trùng đề tài churn trong lớp (#15, #24) | Phải đổi đề | Nhấn mạnh khác lĩnh vực, khác dữ liệu, khác quyết định (tư vấn học tập và hỗ trợ tài chính); hỏi giảng viên sớm |

---

## Checklist trước khi nộp

- [ ] Mô hình chính không dùng cột HK2
- [ ] Đã bỏ nhóm Enrolled và ghi số dòng bị bỏ
- [ ] Chia stratified 60/20/20, tiền xử lý trong Pipeline, test chạy một lần
- [ ] Có Dummy và 3 baseline quản trị
- [ ] Báo cáo ROC-AUC, PR-AUC, recall, Precision@K, Lift@K, Units@K
- [ ] Ma trận giá trị × rủi ro, top‑K kèm loại hỗ trợ gợi ý
- [ ] Kịch bản 3 mốc thời gian (nhập học / HK1 / HK2)
- [ ] Dashboard chạy được với thanh trượt K
- [ ] Ghi rõ giả định (K, khối lượng học làm giá trị, thời điểm của cột tài chính) và giới hạn
