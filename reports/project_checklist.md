# Checklist & Nhật ký kiểm chứng dự án — Olist Late Delivery Prediction

**Nhóm 5 · Môn Máy học · Cập nhật bởi Thành viên 3 (Nhiệm vụ 10)**

---

## 1. Thông tin chung & Môi trường kiểm chứng

| Hạng mục | Giá trị |
| --- | --- |
| Ngày kiểm chứng | `2026-12-20` |
| Nhánh Git | `thanh-vien-3` (theo dõi `origin/thanh-vien-3`, nền `main` tại `c653daa`) |
| Môi trường kiểm chứng (TV3) | Python `3.13.17` · pandas `3.1.1` · numpy `2.5.5` · scikit-learn `1.9.1` · joblib `1.6.0` |
| Môi trường công bố (TV1/TV2) | Python `3.12.7` · pandas `3.1.2` · scikit-learn `1.9.1` |
| Kiểm tra `requirements.txt` | **PASS (`15/15` gói thỏa mãn, mã hóa UTF-8 không BOM)** |
| Tổng kiểm thử tự động | **PASS (`32/32 OK`: `10` TV1 + `9` TV2 + `13` TV3)** |

> Lưu ý: Tệp [requirements.txt](../requirements.txt) giữ cố định `scikit-learn==1.9.1` và `joblib==1.6.0` để nạp chính xác [best_model.joblib](../models/best_model.joblib) không phát sinh cảnh báo lệch phiên bản.

---

## 2. Bảng kiểm tra sản phẩm theo phân công 3 tuần (33 hạng mục)

### Tuần 1 — Thành viên 1 (Data Engineering & EDA, 10/11 hoàn thành)

| Mã | Hạng mục | Sản phẩm chính | Trạng thái |
| --- | --- | --- | --- |
| 01 | Hiểu dữ liệu & cấu trúc 9 bảng Olist | [01_data_understanding.ipynb](../notebooks/01_data_understanding.ipynb) | [x] Đạt |
| 02 | Kiểm tra Missing, trùng lặp, kiểu dữ liệu, lỗi nghiệp vụ | [02_data_quality.ipynb](../notebooks/02_data_quality.ipynb), `reports/data_quality/*.csv` | [x] Đạt |
| 03 | Biến mục tiêu `late_delivery` & chia tập theo thời gian | [03_data_splitting.ipynb](../notebooks/03_data_splitting.ipynb), [data_splitting.py](../scripts/data_splitting.py), [order_base.csv](../data/interim/order_base.csv), [split_assignments.csv](../data/interim/split_assignments.csv) | [x] Đạt |
| 04 | Làm sạch dữ liệu theo quy tắc cố định | [04_data_cleaning.ipynb](../notebooks/04_data_cleaning.ipynb), [data_cleaning.py](../scripts/data_cleaning.py), `data/interim/*_clean.csv` | [x] Đạt |
| 05 | Feature Engineering từ 6 nhóm bảng | [05_feature_engineering.ipynb](../notebooks/05_feature_engineering.ipynb), [feature_engineering.py](../scripts/feature_engineering.py), `data/interim/order_*_features.csv` | [x] Đạt |
| 06 | Tổng hợp đặc trưng cấp đơn hàng | [build_dataset.py](../scripts/build_dataset.py), [order_features.csv](../data/interim/order_features.csv) | [x] Đạt |
| 07 | Kiểm tra Data Leakage & tính sẵn có đặc trưng | [leakage_checks.py](../scripts/leakage_checks.py), [leakage_checks.csv](data_quality/leakage_checks.csv) | [x] Đạt |
| 08 | Xuất Train/Validation/Test & Data Dictionary | [train.csv](../data/processed/train.csv), [validation.csv](../data/processed/validation.csv), [test.csv](../data/processed/test.csv), [data_dictionary.csv](../data/processed/data_dictionary.csv) | [x] Đạt |
| 09 | EDA trên Train & biểu đồ trực quan | [06_eda.ipynb](../notebooks/06_eda.ipynb), `reports/eda/*.csv`, `reports/figures/*.png` | [x] Đạt |
| 10 | Script xử lý dữ liệu & kiểm thử tự động | [data_loader.py](../scripts/data_loader.py), [test_data.py](../tests/test_data.py) (`10/10 OK`) | [x] Đạt |
| 11 | Báo cáo Word tổng hợp toàn nhóm | `reports/final_report.docx` | [ ] Chờ TV1 tổng hợp sau Tuần 3 |

### Tuần 2 — Thành viên 2 (Preprocessing & Modeling, 10/11 hoàn thành)

| Mã | Hạng mục | Sản phẩm chính | Trạng thái |
| --- | --- | --- | --- |
| 01 | Kiểm tra đầu vào, loại ID/metadata & thống nhất cấu hình | [config.py](../scripts/config.py), [input_checks.csv](metrics/input_checks.csv) | [x] Đạt |
| 02 | Imputation cho biến số và danh mục | [preprocessing.py](../scripts/preprocessing.py) | [x] Đạt |
| 03 | Encoding & Scaling phù hợp thuật toán | [preprocessing.py](../scripts/preprocessing.py) | [x] Đạt |
| 04 | ColumnTransformer & Pipeline (fit riêng từng fold) | [preprocessing.py](../scripts/preprocessing.py) | [x] Đạt |
| 05 | Kiểm tra mất cân bằng lớp & `class_weight` | [preprocessing.py](../scripts/preprocessing.py), [class_balance.csv](metrics/class_balance.csv) | [x] Đạt |
| 06 | Baseline `DummyClassifier` | [baseline.py](../scripts/baseline.py), [baseline_metrics.csv](metrics/baseline_metrics.csv) | [x] Đạt |
| 07 | Huấn luyện Logistic Regression | [train.py](../scripts/train.py), [09_logistic_regression.ipynb](../notebooks/09_logistic_regression.ipynb) | [x] Đạt |
| 08 | Huấn luyện KNN, Decision Tree, Random Forest, HistGradientBoosting | [train.py](../scripts/train.py), [10_knn.ipynb](../notebooks/10_knn.ipynb), [11_tree_models.ipynb](../notebooks/11_tree_models.ipynb) | [x] Đạt |
| 09 | Kiểm định theo thời gian & khả dụng nhãn ở từng fold | [model_comparison.py](../scripts/model_comparison.py), [folds.csv](metrics/folds.csv), [temporal_cv.csv](metrics/temporal_cv.csv) | [x] Đạt |
| 10 | So sánh chỉ số, chọn ứng viên & báo cáo TV2 | [model_comparison.csv](metrics/model_comparison.csv), [report_tv2.docx](report_tv2.docx), [test_tv2.py](../tests/test_tv2.py) (`9/9 OK`) | [x] Đạt |
| 11 | Slide thuyết trình tổng hợp toàn nhóm | `presentation/final_presentation.pptx` | [ ] Chờ TV2 hoàn thiện sau Dashboard |

### Tuần 3 — Thành viên 3 (Optimization & Evaluation, 10/11 hoàn thành)

| Mã | Hạng mục | Sản phẩm chính / Kết quả chính | Trạng thái |
| --- | --- | --- | --- |
| 01 | Kiểm tra tái lập Pipeline TV2 & thiết lập tìm kiếm | [model_tuning.py](../scripts/model_tuning.py) (`6/6 PASS`, khớp thứ hạng TV2) | [x] Đạt |
| 02 | Tối ưu siêu tham số bằng CV thời gian trên Train | [tuning_results.csv](metrics/tuning_results.csv) (`68` cấu hình × `3` kỳ = `204` lượt fit) | [x] Đạt |
| 03 | Phân tích Overfitting / Underfitting (Train, CV, Val) | [tuning_results.csv](metrics/tuning_results.csv) (`68 × 36`: `47 Good Fit`, `12 Overfitting`, `9 Underfitting`) | [x] Đạt |
| 04 | Chọn mô hình, tối ưu ngưỡng trên Val & cố định Pipeline | [best_params.json](metrics/best_params.json) (`LogisticRegression`, `C=0.1`, ngưỡng `0.115349`) | [x] Đạt |
| 05 | Đánh giá cuối cùng trên Test (không chỉnh mô hình theo Test) | [evaluate.py](../scripts/evaluate.py) (`AP=0.0812` gấp `1.88×` Dummy, `ROC-AUC=0.6687`) | [x] Đạt |
| 06 | Xuất chỉ số đánh giá, Confusion Matrix & dự đoán Test | [final_metrics.csv](metrics/final_metrics.csv) (`4×22`), [confusion_matrix.csv](metrics/confusion_matrix.csv) (`4×11`), [predictions.csv](metrics/predictions.csv) (`14.265×10`) | [x] Đạt |
| 07 | Feature Importance, phân tích lỗi & báo cáo Word TV3 | [model_interpretation.py](../scripts/model_interpretation.py), [feature_importance.csv](metrics/feature_importance.csv) (`46×14`), [error_analysis.csv](metrics/error_analysis.csv) (`42×20`), [report_tv3.docx](report_tv3.docx) (`46.210` bytes) | [x] Đạt |
| 08 | Lưu Pipeline đã huấn luyện & thông tin ngưỡng | [best_model.joblib](../models/best_model.joblib) (`2.963` bytes), [best_params.json](metrics/best_params.json) | [x] Đạt |
| 09 | Chức năng dự đoán dữ liệu mới & kiểm thử tự động | [predict.py](../scripts/predict.py), [test_predict.py](../tests/test_predict.py) (`13/13 OK`) | [x] Đạt |
| 10 | Hoàn thiện README, requirements & kiểm tra chạy lại | [README.md](../README.md), [requirements.txt](../requirements.txt), [project_checklist.md](project_checklist.md) | [x] Đạt |
| 11 | Dashboard Power BI tối đa 2 trang | [POWERBI_BUILD_GUIDE.md](../dashboard/POWERBI_BUILD_GUIDE.md), [power_query_m.pq](../dashboard/power_query_m.pq), [dax_measures.dax](../dashboard/dax_measures.dax), [powerbi_theme.json](../dashboard/powerbi_theme.json) (`dashboard/late_delivery_dashboard.pbix`) | [ ] Đã chuẩn bị bộ tài nguyên (chờ lưu `.pbix` bằng Power BI Desktop) |

---

## 3. Kiểm tra quy tắc chống Data Leakage & Cô lập tập Test

| Tiêu chí | Kết quả kiểm chứng | Trạng thái |
| --- | --- | --- |
| Báo cáo Data Leakage (TV1) | `33 PASS`, `0 FAIL`, `5 ASSUMPTION` ([leakage_checks.csv](data_quality/leakage_checks.csv)) | PASS |
| Không trùng đơn giữa Train / Validation / Test | Train ∩ Val = `0`, Train ∩ Test = `0`, Val ∩ Test = `0` | PASS |
| Ranh giới thời gian giữa các tập | `last_val_delivery (2018-06-19 02:44:33) < first_test_approval (2018-06-19 04:17:07)` | PASS |
| Cô lập Test khi chọn mô hình & tối ưu ngưỡng | `locked_pipeline_spec.test_set_touched = false` trong [best_params.json](metrics/best_params.json) | PASS |
| Toàn vẹn Pipeline đã đóng gói | [best_model.joblib](../models/best_model.joblib) khớp `SHA-256: ff2f98b2bdc59179ab66fd12c7b2121f3121c9abc6854be4f1fb024bac385ec3` | PASS |
| Không tinh chỉnh ngược theo Test | Bất biến cả 5 tệp khóa trước/sau `model_interpretation.py` và `evaluate.py` | PASS |
| Bảo toàn tệp bàn giao của TV1 & TV2 | `git diff` chỉ cập nhật `README.md` & `requirements.txt` (không sửa mã nguồn/báo cáo gốc TV1/TV2) | PASS |

---

## 4. Nhật ký chạy lại kiểm chứng toàn dự án (End-to-End Reproducibility)

Toàn bộ 8 bước dưới đây được chạy trực tiếp tại thư mục gốc dự án trên nhánh `thanh-vien-3` mà **không ghi đè** các kết quả đã công bố của TV1/TV2 và TV3:

| # | Lệnh kiểm chứng | Mã thoát | Kết quả thực tế |
| --- | --- | :---: | --- |
| 1 | Kiểm tra `requirements.txt` qua `packaging.requirements` & `importlib.metadata` | `0` | `REQUIREMENTS CHECK PASS: 15/15 packages satisfied` |
| 2 | `python scripts/data_loader.py` | `0` | `DATA LOADING SUCCESS` — đọc đủ `9/9` bảng CSV gốc (`99,441` orders, `1,000,163` geolocation, ...) |
| 3 | `python scripts/model_tuning.py --mode check --skip-knn` | `0` | `6/6 PASS` hợp đồng dữ liệu & cô lập Test; khớp thứ hạng `5/5` mô hình TV2; `68` cấu hình × `3` kỳ = `204` lượt fit `PASS` |
| 4 | `python scripts/model_tuning.py --mode save` | `0` | `6/6 PASS` hợp đồng dữ liệu; `5/5 PASS` tái nạp (`max\|Δp\|=0.00e+00`, `2,963` bytes, SHA-256 `ff2f98b2bdc5...` lũy đẳng) |
| 5 | `python scripts/evaluate.py --no-export` | `0` | `6/6 PASS` tập Test (`14,265` đơn); `AP=0.0812` (`1.88×` Dummy), `ROC-AUC=0.6687`; bất biến `best_params.json`: `PASS` |
| 6 | Tái xuất `model_interpretation.py` (`report_tv3.docx`) | `0` | `PASS` — `feature_importance` `(46, 14)`, `error_analysis` `(42, 20)`, `report_tv3.docx` (`46,210` bytes, đã sửa lặp `Nhóm 5` và bổ sung danh sách bàn giao), `5/5` tệp khóa bất biến |
| 7 | `python scripts/predict.py --demo` | `0` | Dự đoán 3 đơn mẫu đúng ngưỡng `0.115349` (`LOW=0`, `HIGH=1`, `EDGE=1`, không ghi tệp rác) |
| 8 | `python -m unittest discover -s tests -v` | `0` | `Ran 32 tests — OK` (`10` `test_data.py` + `9` `test_tv2.py` + `13` `test_predict.py`) |
| 9 | Kiểm định bộ tài nguyên Power BI `dashboard/` | `0` | `THEME JSON PASS` (`8` màu), `9/9` Power Query M khớp CSV, `DAX COLUMN REFS PASS` (gồm 3 Measure `%` chia `100`), `KPI MATCH PASS`, liên kết nội bộ `PASS` |

---

## 5. Hạng mục còn lại trước khi bàn giao cuối cùng

1. **TV3 — Nhiệm vụ 11:** Mở Microsoft Power BI Desktop, nạp bộ tài nguyên trong `dashboard/` ([POWERBI_BUILD_GUIDE.md](../dashboard/POWERBI_BUILD_GUIDE.md), [power_query_m.pq](../dashboard/power_query_m.pq), [dax_measures.dax](../dashboard/dax_measures.dax), [powerbi_theme.json](../dashboard/powerbi_theme.json)), đối chiếu 12 KPI và lưu thành `dashboard/late_delivery_dashboard.pbix`.
2. **TV1 — Nhiệm vụ 11:** Tổng hợp nội dung từ TV2 và TV3 vào báo cáo Word toàn nhóm (`reports/final_report.docx`).
3. **TV2 — Nhiệm vụ 11:** Bổ sung kết quả Test và ảnh/tóm tắt Dashboard vào slide thuyết trình (`presentation/final_presentation.pptx`).
