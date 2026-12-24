# BÁO CÁO THÀNH VIÊN 3

## 1. Thông tin sinh viên

| Thông tin | Nội dung |
|---|---|
| Họ và tên | Đỗ Thành Trực |
| Mã số sinh viên | 2451062043 |
| Nhóm | 5 |
| Môn | Máy học |
| Đề tài | Dự đoán khả năng giao hàng trễ của đơn hàng thương mại điện tử sử dụng dữ liệu Olist và Machine Learning |

## 2. Bảng phân công nhiệm vụ của nhóm

| Thành viên | Công việc được phân công | Tỷ lệ công việc |
|---|---|---:|
| Thành viên 1 (Nhóm trưởng) | Tìm hiểu, kiểm tra và làm sạch dữ liệu; tạo biến mục tiêu, chia tập theo thời gian; xây dựng đặc trưng, tổng hợp bộ dữ liệu, kiểm tra Data Leakage; tạo Data Dictionary, EDA, hoàn thiện mã nguồn và kiểm thử; tổng hợp báo cáo Word của nhóm. | ≈ 33,33% |
| Thành viên 2 | Kiểm tra dữ liệu đầu vào; xử lý dữ liệu thiếu, mã hóa, chuẩn hóa và mất cân bằng lớp; xây dựng Pipeline và mô hình cơ sở; huấn luyện Logistic Regression, Decision Tree, Random Forest và Boosting; kiểm định theo thời gian, so sánh và chọn ứng viên; thiết kế slide thuyết trình. | ≈ 33,33% |
| Thành viên 3 | Kiểm tra Pipeline; tối ưu siêu tham số và ngưỡng dự đoán; phân tích Overfitting/Underfitting; đánh giá cuối cùng trên Test; giải thích mô hình, phân tích lỗi, lưu mô hình, xây dựng và kiểm thử chức năng dự đoán; hoàn thiện README, requirements và kiểm tra khả năng tái lập dự án. | ≈ 33,33% |
| **Tổng cộng** | **32 nhiệm vụ thực hiện (11 của TV1, 11 của TV2, 10 của TV3).** | **100%** |

*Ghi chú: Hạng mục Dashboard Power BI (mục 11 ban đầu của Thành viên 3) đã được lược bỏ theo yêu cầu của Nhóm trưởng và gỡ khỏi repository để dự án tinh gọn.*

## 3. Công việc thành viên 3 đã hoàn thành

| STT | Công việc | Kết quả thực hiện |
|---:|---|---|
| 1 | Kiểm tra tái lập Pipeline TV2 | Xác nhận `6/6` điều kiện hợp đồng dữ liệu, cô lập tuyệt đối `test.csv`, tái lập chính xác thứ hạng `6/6` mô hình TV2 trong bộ nhớ và thiết lập không gian tìm kiếm siêu tham số. |
| 2 | Tối ưu siêu tham số theo thời gian trên Train | Thực thi **68 cấu hình × 3 kỳ CV mở rộng = 204 lượt fit** trên Train (`40` Logistic Regression `GridSearchCV`, `16` HistGradientBoosting `RandomizedSearchCV`, `12` Random Forest `RandomizedSearchCV`), xuất `reports/metrics/tuning_results.csv`. |
| 3 | Phân tích Overfitting / Underfitting | Đối chiếu điểm Train (CV & Full Train), CV và Validation cho toàn bộ 68 cấu hình (`68 × 36` cột): phân loại **47 Good Fit**, **12 Overfitting** và **9 Underfitting**. |
| 4 | Chọn mô hình, tối ưu ngưỡng & khóa Pipeline | Chốt `Logistic Regression` (`C=0,1`, `lbfgs`, `L2`, `class_weight=null`, hạng CV `#1`, `Good Fit`) và ngưỡng `max_f1` trên Validation **`0,115349`** (`0.1153491273982223`); lưu khóa vào `reports/metrics/best_params.json` (`test_set_touched = false`). |
| 5 | Đánh giá cuối cùng trên tập Test | Huấn luyện Pipeline chỉ trên Train (`63.476` đơn), mở `test.csv` (`14.265` đơn) một lần duy nhất với ngưỡng đã khóa; đạt `AP = 0,0812` (gấp `1,88×` Dummy), `ROC-AUC = 0,6687`, `Recall = 36,95%`. |
| 6 | Xuất chỉ số, Confusion Matrix & dự đoán Test | Xuất và kiểm tra chéo 3 bảng CSV: `final_metrics.csv` (`4×22`), `confusion_matrix.csv` (`4×11`) và `predictions.csv` (`14.265×10`). |
| 7 | Giải thích mô hình, phân tích lỗi & báo cáo | Tính hệ số chuẩn hóa, Odds Ratio, Permutation Importance (`feature_importance.csv`, `46×14`); phân tích lỗi 5 chiều & dịch chuyển phân phối (`error_analysis.csv`, `42×20`); xuất `reports/report_tv3.docx` và báo cáo Markdown này. |
| 8 | Lưu Pipeline và thông tin ngưỡng | Lưu trực tiếp `sklearn.pipeline.Pipeline` vào `models/best_model.joblib` (`2.963` bytes, nén `joblib` mức `3`, `SHA-256` khớp với `reports/metrics/best_params.json`). |
| 9 | Xây dựng chức năng dự đoán & kiểm thử | Hoàn thiện `scripts/predict.py` (API & CLI `--demo`/`--input`/`--json`, kiểm tra SHA-256, xử lý an toàn `NaN`/`None`/`UNKNOWN`) và `tests/test_predict.py` (**13/13** bài kiểm thử đạt). |
| 10 | Hoàn thiện tài liệu & kiểm tra chạy lại | Cập nhật `README.md`, chuẩn hóa `requirements.txt` (UTF-8 không BOM, `15/15` gói thỏa mãn), lập `reports/project_checklist.md` và kiểm chứng toàn bộ **32/32** bài kiểm thử tự động đạt. |

**Trạng thái:** Hoàn thành 100% công việc được giao cho thành viên 3 (phần Dashboard Power BI đã lược bỏ theo yêu cầu của Nhóm trưởng).

### Kết quả tối ưu siêu tham số và chọn ngưỡng trên Validation

Toàn bộ quá trình tìm kiếm siêu tham số giữ nguyên 3 kỳ kiểm định chéo mở rộng theo thời gian trên Train của Thành viên 2 (không sử dụng Validation hoặc Test). Kết quả tốt nhất của từng họ mô hình:

| Hạng CV | Mô hình | Phương pháp | `cv_AP_mean` | `cv_AP_std` | `val_AP` | `val_ROC_AUC` | Trạng thái | Lựa chọn |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | Logistic Regression | `GridSearchCV` (40) | 0,1384 | 0,0620 | 0,1250 | 0,7689 | Good Fit | **Đã chốt** |
| 40 | Random Forest | `RandomizedSearchCV` (12) | 0,1290 | 0,0594 | 0,1086 | 0,7325 | Overfitting | Không |
| 41 | HistGradientBoosting | `RandomizedSearchCV` (16) | 0,1275 | 0,0634 | 0,1179 | 0,7548 | Overfitting | Không |

Cấu hình `Logistic Regression` chốt có `pipeline_params = {"model__C": 0.1, "model__class_weight": null, "model__l1_ratio": 0.0, "model__solver": "lbfgs"}`. Sau khi quét `12.236` mốc ngưỡng trên Validation (`12.237` đơn, `535` đơn trễ = `4,37%`):

| Cấu hình trên Validation | Ngưỡng | Precision | Recall | F1 | F2 | Accuracy | TP | FP | FN | Cảnh báo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ngưỡng mặc định (`class_weight=null`) | 0,5000 | 0,00% | 0,00% | 0,0000 | 0,0000 | 95,63% | 0 | 0 | 535 | 0 |
| Mốc TV2 (`class_weight="balanced"`) | 0,5000 | 9,17% | 69,53% | 0,1621 | — | 68,56% | 372 | 3.684 | 163 | 4.056 |
| Tham chiếu `max_f2` | 0,0808 | 11,56% | 60,75% | 0,1943 | 0,3282 | 77,97% | 325 | 2.486 | 210 | 2.811 |
| **Ngưỡng chốt `max_f1`** | **0,1153** | **15,07%** | **36,64%** | **0,2135** | **0,2848** | **88,20%** | **196** | **1.105** | **339** | **1.301** |

So với cấu hình mặc định của Thành viên 2, ngưỡng chốt giúp tăng `F1` từ `0,1621` lên `0,2135` (`+0,0514`), tăng `Precision` từ `9,17%` lên `15,07%` và cắt giảm **70,0%** số cảnh báo sai (`3.684 → 1.105` đơn).

![So sánh tối ưu siêu tham số và chẩn đoán Overfitting/Underfitting](reports/evaluation/01_tuning_overfitting_comparison.png)

![Đường cong tối ưu ngưỡng phân loại trên tập Validation](reports/evaluation/02_validation_threshold_optimization.png)

### Kết quả đánh giá cuối cùng trên tập Test

Pipeline đã khóa chỉ được huấn luyện trên Train (`63.476` đơn), giữ nguyên siêu tham số và ngưỡng `0,115349` khi mở Test (`14.265` đơn từ `19/06/2018 04:17:07`, `617` đơn trễ = `4,33%`) một lần duy nhất. Ranh giới thời gian giữa Validation và Test được xác nhận nghiêm ngặt (`last_val_delivery = 19/06/2018 02:44:33 < first_test_approval = 19/06/2018 04:17:07`).

| Tập dữ liệu | Mô hình | Số đơn | Tỷ lệ trễ | Ngưỡng | AP | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | Cảnh báo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | Logistic Regression | 63.476 | 6,67% | 0,1153 | 0,1430 | 0,6848 | 84,17% | 15,92% | 32,08% | 0,2128 | 0,2667 | 8.531 |
| Validation | Logistic Regression | 12.237 | 4,37% | 0,1153 | 0,1250 | 0,7689 | 88,20% | 15,07% | 36,64% | 0,2135 | 0,2848 | 1.301 |
| **Test (cuối)** | **Logistic Regression** | **14.265** | **4,33%** | **0,1153** | **0,0812** | **0,6687** | **75,68%** | **6,89%** | **36,95%** | **0,1162** | **0,1974** | **3.308** |
| Test (baseline) | Dummy (Baseline) | 14.265 | 4,33% | 0,5000 | 0,0433 | 0,5000 | 95,67% | 0,00% | 0,00% | 0,0000 | 0,0000 | 0 |

Trên tập Test, mô hình vượt Dummy Baseline ở các chỉ số xếp hạng và phát hiện lớp thiểu số: `AP` **gấp 1,88×** (`0,0812` so với `0,0433`), `Precision Lift` **1,59×** so với tỷ lệ nền (`6,89%` so với `4,33%`) và giữ nguyên độ nhạy `Recall = 36,95%` tương đương Validation.

| Thực tế \ Dự đoán | Dự đoán đúng hạn / sớm | Dự đoán cảnh báo trễ |
|---|---:|---:|
| **Đúng hạn / sớm** | **10.568** (`TN`, 74,08%) | **3.080** (`FP`, 21,59%) |
| **Giao trễ** | **389** (`FN`, 2,73%) | **228** (`TP`, 1,60%) |

![Đánh giá cuối cùng trên tập Test: Confusion Matrix, ROC Curve và Precision-Recall Curve](reports/evaluation/03_final_test_evaluation.png)

### Giải thích mô hình, phân tích lỗi và chức năng dự đoán

- **Đặc trưng ảnh hưởng mạnh nhất:** theo hệ số chuẩn hóa `β`, các yếu tố chính gồm `customer_state_AL` (`+0,9092`, OR `2,482`), `customer_state_PR` (`-0,6563`), `customer_state_MG` (`-0,6454`), `promised_days` (`-0,6246`, OR `0,535`), `customer_state_SP` (`-0,5476`), `customer_state_DF` (`-0,5187`), `customer_state_RJ` (`+0,4230`, OR `1,527`), `customer_state_MA` (`+0,4020`, OR `1,495`) và `same_state_ratio` (`-0,3081`, OR `0,735`). Theo Permutation Importance trên 20 đặc trưng gốc, `promised_days` gây sụt giảm AP mạnh nhất trên cả Validation (`0,0575`) lẫn Test (`0,0406`).
- **Phân tích lỗi & dịch chuyển phân phối theo thời gian:** trên tập Test, `promised_days` trung bình giảm **22,5%** từ `24,22` ngày (Validation) xuống `18,78` ngày (Test) trong khi tỷ lệ giao trễ thực tế giữ ở `4,33%`.
  - **False Positive (`3.080` đơn):** tập trung ở tuyến liên bang xa `>= 500 km` (`2.034/3.080 = 66,0%` tổng số FP; cự ly TB nhóm FP `944,0 km`, tỷ lệ nội bang `7,5%`, hạn giao TB `17,58` ngày).
  - **False Negative (`389` đơn):** tập trung ở đơn nội bang gần (`322/389 = 82,8%` tổng số FN; tỷ lệ cùng bang TB `82,8%`, trung vị `promised_days = 8,0` ngày, xác suất dự đoán TB `0,0813`).
- **Đóng gói & dự đoán dữ liệu mới:** đối tượng `sklearn.pipeline.Pipeline` (`['prep', 'model']`) được lưu tại `models/best_model.joblib` (`2.963` bytes, `SHA-256: ff2f98b2bdc59179ab66fd12c7b2121f3121c9abc6854be4f1fb024bac385ec3`). Script `scripts/predict.py` tự động xác minh SHA-256, chuẩn hóa 20 đặc trưng (chống rò rỉ cột dư, xử lý `NaN`/`None`/`""`/`"UNKNOWN"`), hỗ trợ dự đoán qua Python API và CLI (`--demo`, `--input`, `--json`).
- **Kiểm thử & khả năng tái lập:** toàn bộ dự án đạt **32/32** bài kiểm thử tự động (`10` `test_data.py` + `9` `test_tv2.py` + `13` `test_predict.py`).

![Giải thích Feature Importance theo hệ số chuẩn hóa và Permutation Importance](reports/evaluation/04_feature_importance.png)

![Phân bố lỗi FP/FN theo tuyến vận chuyển và dịch chuyển phân phối promised_days](reports/evaluation/05_error_analysis_and_drift.png)

### Hạn chế và hướng cải tiến

1. **Dịch chuyển phân phối theo thời gian (Drift):** chính sách rút ngắn `promised_days` và cải thiện tốc độ vận hành ở giai đoạn cuối (06–08/2018) làm giảm `ROC-AUC` từ `0,7689` xuống `0,6687` và tăng tỷ lệ cảnh báo khi giữ ngưỡng tĩnh.
2. **Giả định tuyến tính:** `Logistic Regression` chưa mô hình hóa tương tác phi tuyến (ví dụ đơn nội bang nhưng hạn giao rất ngắn `<= 10` ngày).
3. **Giới hạn dữ liệu đầu vào:** thiếu thông tin tồn đọng vận hành thời gian thực của nhà bán/hãng vận chuyển và vẫn phụ thuộc 5 giả định trong `reports/data_quality/leakage_checks.csv`.
4. **Hướng cải tiến:** bổ sung đặc trưng tương tác (`promised_days / max_distance_km`, khối lượng đơn đang chờ của seller), hiệu chỉnh xác suất (Platt/Isotonic trên Validation) và tái huấn luyện định kỳ theo cửa sổ trượt.

## 4. Xác nhận bàn giao kết quả cuối cho nhóm

Thành viên 3 xác nhận đã hoàn thành toàn bộ phần việc tối ưu hóa, đánh giá cuối cùng, giải thích mô hình, đóng gói, xây dựng chức năng dự đoán và tài liệu hóa, sẵn sàng bàn giao để Thành viên 1 (Nhóm trưởng) tổng hợp báo cáo Word toàn nhóm và Thành viên 2 hoàn thiện slide thuyết trình.

**Sản phẩm bàn giao:**

- Bốn tệp mã nguồn gồm [model_tuning.py](scripts/model_tuning.py), [evaluate.py](scripts/evaluate.py), [model_interpretation.py](scripts/model_interpretation.py) và [predict.py](scripts/predict.py).
- Tệp kiểm thử dự đoán [test_predict.py](tests/test_predict.py) (`13/13` kiểm thử đạt; toàn dự án `32/32` đạt).
- Mô hình đã huấn luyện và khóa [best_model.joblib](models/best_model.joblib) (`2.963` bytes).
- Bảy tệp kết quả chuẩn trong `reports/metrics/`: [tuning_results.csv](reports/metrics/tuning_results.csv), [best_params.json](reports/metrics/best_params.json), [final_metrics.csv](reports/metrics/final_metrics.csv), [confusion_matrix.csv](reports/metrics/confusion_matrix.csv), [predictions.csv](reports/metrics/predictions.csv), [feature_importance.csv](reports/metrics/feature_importance.csv) và [error_analysis.csv](reports/metrics/error_analysis.csv).
- Năm biểu đồ PNG trong `reports/evaluation/`: [01_tuning_overfitting_comparison.png](reports/evaluation/01_tuning_overfitting_comparison.png), [02_validation_threshold_optimization.png](reports/evaluation/02_validation_threshold_optimization.png), [03_final_test_evaluation.png](reports/evaluation/03_final_test_evaluation.png), [04_feature_importance.png](reports/evaluation/04_feature_importance.png) và [05_error_analysis_and_drift.png](reports/evaluation/05_error_analysis_and_drift.png).
- Báo cáo Word [report_tv3.docx](reports/report_tv3.docx), báo cáo Markdown này và checklist kiểm chứng [project_checklist.md](reports/project_checklist.md).
- Tài liệu dự án [README.md](README.md) và [requirements.txt](requirements.txt) (UTF-8, `15/15` gói đã kiểm chứng).

**Lưu ý khi tiếp nhận:** Toàn bộ quá trình chọn mô hình và tối ưu ngưỡng chỉ sử dụng Train và Validation (`test_set_touched = false`); kết quả Test không được dùng để chỉnh lại mô hình hay ngưỡng. Mô hình chỉ áp dụng cho các đơn giao thành công và cần đối chiếu với 5 giả định khả dụng đặc trưng của Thành viên 1. Phiên bản môi trường kiểm chứng của Thành viên 3 là Python `3.13.17`, pandas `3.1.1`, scikit-learn `1.9.1`, joblib `1.6.0` (tương thích với môi trường TV1/TV2: Python `3.12.7`, scikit-learn `1.9.1`).

| Thông tin bàn giao | Nội dung |
|---|---|
| Người bàn giao | Đỗ Thành Trực – Thành viên 3 |
| Người tiếp nhận | Huỳnh Hữu Phước (TV1 – Nhóm trưởng) & Ngô Hoàng Long (TV2) |
| Ngày hoàn thành | 22/12/2026 |
| Ngày bàn giao | 22/12/2026 |
