# BÁO CÁO THÀNH VIÊN 2

## 1. Thông tin sinh viên

| Thông tin | Nội dung |
|---|---|
| Họ và tên | Ngô Hoàng Long |
| Mã số sinh viên | 2451062023 |
| Nhóm | 5 |
| Môn | Máy học |
| Đề tài | Dự đoán khả năng giao hàng trễ của đơn hàng thương mại điện tử sử dụng dữ liệu Olist và Machine Learning |

## 2. Bảng phân công nhiệm vụ của nhóm

| Thành viên | Công việc được phân công | Tỷ lệ công việc |
|---|---|---:|
| Thành viên 1 (Nhóm trưởng) | Tìm hiểu, kiểm tra và làm sạch dữ liệu. Tạo biến mục tiêu, chia tập theo thời gian. Xây dựng đặc trưng, tổng hợp bộ dữ liệu, kiểm tra Data Leakage. Tạo Data Dictionary, EDA, hoàn thiện mã nguồn và kiểm thử. Tổng hợp báo cáo Word của nhóm. | ≈ 33,33% |
| Thành viên 2 | Kiểm tra dữ liệu đầu vào. Xử lý dữ liệu thiếu, mã hóa, chuẩn hóa và mất cân bằng lớp. Xây dựng Pipeline và mô hình cơ sở. Huấn luyện Logistic Regression, Decision Tree, Random Forest và Boosting. Kiểm định theo thời gian, so sánh và chọn ứng viên. Thiết kế slide thuyết trình. | ≈ 33,33% |
| Thành viên 3 | Kiểm tra Pipeline. Tối ưu siêu tham số và ngưỡng dự đoán. Phân tích Overfitting/Underfitting. Đánh giá cuối cùng trên Test. Giải thích mô hình, phân tích lỗi, lưu mô hình, xây dựng và kiểm thử chức năng dự đoán. Hoàn thiện README, requirements, kiểm tra khả năng tái lập và xây dựng Dashboard Power BI. | ≈ 33,33% |
| **Tổng cộng** | **33 nhiệm vụ, chia đều 11 nhiệm vụ cho mỗi thành viên.** | **100%** |

*Mỗi thành viên phụ trách 11 trong 33 nhiệm vụ. Tỷ lệ làm tròn theo số nhiệm vụ và chưa tính đến độ khó hoặc thời gian thực hiện.*

## 3. Công việc thành viên 2 đã hoàn thành

| STT | Công việc | Kết quả thực hiện |
|---:|---|---|
| 1 | Kiểm tra dữ liệu đầu vào | Kiểm tra cấu trúc 24 cột, nhãn và mã đơn hàng. Train và Validation không trùng đơn hàng. |
| 2 | Xử lý dữ liệu thiếu | Phát hiện 8 cột số có giá trị thiếu trên Train. Dùng `SimpleImputer` điền trung vị cho biến số và giá trị phổ biến nhất nếu thiếu bang của khách hàng. |
| 3 | Mã hóa biến phân loại | Dùng `OneHotEncoder` chuyển `customer_state` thành 27 cột nhị phân và xử lý được các bang chưa gặp khi huấn luyện. |
| 4 | Chuẩn hóa dữ liệu | Dùng `StandardScaler` cho 19 biến số. Sau tiền xử lý, mỗi đơn có 46 đặc trưng. Cả hai ma trận đều không còn giá trị thiếu hoặc vô hạn. |
| 5 | Xử lý mất cân bằng lớp | Dùng `class_weight="balanced"` cho Logistic Regression và ba mô hình cây để tăng trọng số cho lớp giao trễ. |
| 6 | Xây dựng Pipeline | Dùng `ColumnTransformer` xử lý riêng từng kiểu biến. Ghép bộ tiền xử lý với mô hình trong Pipeline để chỉ học thống kê từ phần dữ liệu huấn luyện của từng kỳ. |
| 7 | Xây dựng mô hình cơ sở | Dùng `DummyClassifier` luôn dự đoán đúng hạn. Mô hình đạt Accuracy 95,63% trên Validation nhưng bỏ sót cả 535 đơn trễ. |
| 8 | Huấn luyện mô hình | Huấn luyện Logistic Regression, Decision Tree, Random Forest và HistGradientBoosting theo phân công. Bổ sung KNN với 5 láng giềng có trọng số bằng nhau để đối chiếu. |
| 9 | Kiểm định theo thời gian | Thực hiện 18 lượt kiểm định cho 6 cấu hình qua 3 kỳ trên Train. Mỗi kỳ chỉ dùng các đơn đã giao trước thời điểm bắt đầu kỳ kiểm định để huấn luyện. |
| 10 | So sánh và chọn ứng viên | Chọn Logistic Regression để thành viên 3 tiếp tục tối ưu. Mô hình đạt Average Precision (AP) cao nhất trong cả 3 kỳ và trên Validation. |

**Trạng thái** — Đã hoàn thành phần lập trình, kiểm định và báo cáo kết quả. Phần thiết kế slide thuyết trình đang tạm hoãn.

### Kết quả tiền xử lý dữ liệu

Nhóm dự đoán nguy cơ giao trễ tại thời điểm xác nhận đơn hàng (`order_approved_at`). Nhãn `late_delivery` bằng 1 với đơn trễ và 0 với đơn đúng hạn hoặc sớm.

Train có 63.476 đơn, gồm 4.233 đơn trễ (6,67%). Validation có 12.237 đơn, gồm 535 đơn trễ (4,37%). Hai tập không trùng order_id. Giữ nguyên phân tập theo thời gian. Sau khi loại `order_id`, `customer_id`, `late_delivery` và `split`, còn 20 đặc trưng đầu vào trước khi mã hóa.

Trong Train, max_distance_km và mean_distance_km mỗi cột thiếu 324 giá trị. total_weight_g và total_volume_cm3 mỗi cột thiếu 16. Bốn cột total_payment, payment_count, payment_type_count và max_installments mỗi cột thiếu một giá trị.

### Kết quả kiểm định theo thời gian

Nhóm dùng `TimeSeriesSplit` trên các mốc xác nhận đơn hàng và mở rộng tập huấn luyện sau mỗi kỳ. Cột “Loại tạm” đếm các đơn đã xác nhận nhưng chưa giao trước khi kỳ kiểm định bắt đầu. Nhóm chỉ dùng ngày giao thực tế để kiểm tra thời điểm có nhãn. AP đánh giá khả năng xếp hạng đơn có nguy cơ trễ qua nhiều ngưỡng cảnh báo.

| Kỳ | Ngày bắt đầu | Huấn luyện | Loại tạm | Kiểm định | AP hồi quy | AP cơ sở |
|---|---|---:|---:|---:|---:|---:|
| 1 | 11/07/2017 | 14.055 | 1.258 | 15.299 | 0,0816 | 0,0365 |
| 2 | 31/10/2017 | 28.990 | 1.622 | 16.430 | 0,1313 | 0,0881 |
| 3 | 16/01/2018 | 43.945 | 3.097 | 16.434 | 0,1955 | 0,1009 |

| Mô hình | AP kỳ 1 | AP kỳ 2 | AP kỳ 3 | AP trung bình | Độ lệch chuẩn |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,0816 | 0,1313 | 0,1955 | 0,1361 | 0,0571 |
| HistGradientBoosting | 0,0628 | 0,1210 | 0,1844 | 0,1227 | 0,0608 |
| Random Forest | 0,0604 | 0,1181 | 0,1617 | 0,1134 | 0,0508 |
| KNN | 0,0413 | 0,0913 | 0,1147 | 0,0824 | 0,0375 |
| Decision Tree | 0,0384 | 0,0896 | 0,1044 | 0,0775 | 0,0346 |
| Dummy | 0,0365 | 0,0881 | 0,1009 | 0,0752 | 0,0341 |

Logistic Regression dẫn đầu AP trong từng kỳ. AP cơ sở cũng tăng theo tỷ lệ đơn trễ, nên không thể quy toàn bộ mức tăng AP cho việc có thêm dữ liệu.

### Kết quả so sánh trên Validation

Sau kiểm định, huấn luyện lại trên toàn bộ Train. Chọn Average Precision (AP) làm tiêu chí chính vì nhóm cần xếp hạng các đơn có nguy cơ giao trễ qua nhiều ngưỡng. Dùng `predict()` mặc định để tính Precision, Recall và F1. Quy ước Precision bằng 0 nếu không có cảnh báo.

| Mô hình | AP | ROC-AUC | Accuracy | Precision | Recall | F1 | Phát hiện đúng | Cảnh báo sai | Bỏ sót |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,1207 | 0,7647 | 68,56% | 9,17% | 69,53% | 0,1621 | 372 | 3.684 | 163 |
| HistGradientBoosting | 0,1114 | 0,7410 | 70,81% | 9,37% | 65,42% | 0,1639 | 350 | 3.387 | 185 |
| Random Forest | 0,0977 | 0,7003 | 95,36% | 17,65% | 1,68% | 0,0307 | 9 | 42 | 526 |
| KNN | 0,0534 | 0,5554 | 95,18% | 12,33% | 1,68% | 0,0296 | 9 | 64 | 526 |
| Decision Tree | 0,0494 | 0,5356 | 89,31% | 8,31% | 14,39% | 0,1053 | 77 | 850 | 458 |
| Dummy | 0,0437 | 0,5000 | 95,63% | 0,00% | 0,00% | 0,0000 | 0 | 0 | 535 |

![AP trên Validation](reports/modeling/comparison.png)

Dummy luôn chọn đúng hạn nên đạt Accuracy 95,63% và bỏ sót cả 535 đơn trễ. Random Forest có Precision cao nhất (17,65%) nhưng chỉ phát hiện 9 đơn trễ trong 51 cảnh báo. KNN cũng phát hiện 9 đơn trễ với 73 cảnh báo. Decision Tree phát hiện 77 đơn trễ và tạo 850 cảnh báo sai.

### Mô hình đề xuất

**Đề xuất Logistic Regression để tối ưu tiếp.** Mô hình dẫn đầu AP cả ba kỳ, đạt AP trung bình 0,1361 và AP trên Validation 0,1207. Ở ngưỡng mặc định, mô hình phát hiện 372 trong 535 đơn trễ (Recall 69,53%). Chỉ 372 trong 4.056 cảnh báo là chính xác (Precision 9,17%).

| Thực tế | Dự đoán đúng hạn | Dự đoán trễ |
|---|---:|---:|
| Đúng hạn | 8.018 | 3.684 |
| Trễ | 163 | 372 |

![Kết quả Logistic Regression](reports/modeling/Logistic_Regression.png)

HistGradientBoosting đạt F1 cao nhất (0,1639 so với 0,1621). So với cấu hình này, Logistic Regression phát hiện thêm 22 đơn trễ nhưng phát sinh thêm 297 cảnh báo sai. Nếu nguồn lực kiểm tra có hạn, nhóm nên giữ HistGradientBoosting để đối chiếu khi chọn ngưỡng.

## 4. Xác nhận bàn giao cho thành viên 3

Các tệp dưới đây phục vụ việc kiểm tra Pipeline và tối ưu mô hình của thành viên 3. Ngày tiếp nhận sẽ được ghi khi thành viên 3 xác nhận.

**Sản phẩm bàn giao**

- Sáu notebook gồm [07 – Tiền xử lý](notebooks/07_preprocessing.ipynb), [08 – Mô hình cơ sở](notebooks/08_baseline.ipynb), [09 – Logistic Regression](notebooks/09_logistic_regression.ipynb), [10 – KNN](notebooks/10_knn.ipynb), [11 – Mô hình cây](notebooks/11_tree_models.ipynb) và [12 – So sánh mô hình](notebooks/12_model_comparison.ipynb).
- Năm tệp mã nguồn gồm [cấu hình](scripts/config.py), [tiền xử lý](scripts/preprocessing.py), [mô hình cơ sở](scripts/baseline.py), [huấn luyện](scripts/train.py) và [so sánh](scripts/model_comparison.py). Lệnh [tv2_modeling.py](scripts/tv2_modeling.py) vẫn dùng được.
- Hai bảng [kiểm tra đầu vào](reports/metrics/input_checks.csv) và [phân bố lớp](reports/metrics/class_balance.csv). Có 341 đơn Train và 58 đơn Validation thiếu ít nhất một giá trị đầu vào.
- Hai bảng [mô hình cơ sở](reports/metrics/baseline_metrics.csv) và [so sánh trên Validation](reports/metrics/model_comparison.csv).
- Hai bảng [mốc chia kỳ](reports/metrics/folds.csv) và [18 lượt kiểm định](reports/metrics/temporal_cv.csv).
- [Báo cáo Word](reports/report_tv2.docx) và [kiểm thử thành viên 2](tests/test_tv2.py).
- [Bảy biểu đồ](reports/modeling/) gồm sáu hình đánh giá từng cấu hình và một hình so sánh AP.

**Lưu ý khi tiếp nhận**

Giữ nguyên cách chia tập theo thời gian. Chỉ học tham số tiền xử lý trên dữ liệu huấn luyện. Dùng Validation để tối ưu siêu tham số và ngưỡng cảnh báo theo chi phí bỏ sót và khả năng xử lý cảnh báo sai. Điểm dự đoán của mô hình có trọng số lớp chưa qua hiệu chỉnh xác suất. Tập Test gồm 14.265 đơn vẫn dành cho đánh giá cuối cùng.

Kết quả chỉ áp dụng cho các đơn đã giao thành công và phụ thuộc vào năm giả định về thời điểm có thông tin đầu vào tại mục 9 của [README](README.md). Lần chạy báo cáo sử dụng Python 3.12.7, pandas 3.1.2 và scikit-learn 1.9.1.

| Thông tin bàn giao | Nội dung |
|---|---|
| Người bàn giao | Ngô Hoàng Long – Thành viên 2 |
| Người tiếp nhận | Thành viên 3 |
| Ngày hoàn thành phần lập trình và báo cáo | 14/12/2026 |
| Ngày bàn giao | Chờ xác nhận |
