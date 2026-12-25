# Olist Late Delivery Prediction

> **Đồ án cuối kỳ Môn Học máy (Machine Learning)** · **Nhóm 5** · Lớp `DH24DS01` · Ngành Khoa học Dữ liệu · Trường Đại học Mở TP. Hồ Chí Minh
>
> [Báo cáo tổng hợp Word](reports/final_report.docx) · [Báo cáo TV1](bao_cao_thanh_vien_1.md) · [Báo cáo TV2](bao_cao_thanh_vien_2.md) · [Báo cáo TV3](bao_cao_thanh_vien_3.md) · [Checklist kiểm chứng](reports/project_checklist.md)

## 1. Giới thiệu dự án

Dự án sử dụng dữ liệu thương mại điện tử Olist của Brazil để xây dựng mô hình Machine Learning dự đoán khả năng giao hàng trễ của các đơn hàng.

Mục tiêu là phát hiện những đơn hàng có nguy cơ giao trễ ngay từ thời điểm xác nhận đơn hàng, từ đó hỗ trợ doanh nghiệp chủ động kiểm soát quá trình vận chuyển và cải thiện chất lượng dịch vụ.

Đây là bài toán phân loại nhị phân (Binary Classification), trong đó:

- `0`: Đơn hàng được giao đúng hạn hoặc sớm hơn dự kiến.
- `1`: Đơn hàng được giao trễ hơn dự kiến.

Biến mục tiêu của dự án là `late_delivery`.

Thời điểm thực hiện dự đoán là `order_approved_at` (thời điểm xác nhận đơn hàng).

## 2. Nguồn dữ liệu

Dự án sử dụng bộ dữ liệu Brazilian E-Commerce Public Dataset by Olist, được công bố trên Kaggle.

Nguồn dữ liệu: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Bộ dữ liệu bao gồm 9 bảng:

| Bảng dữ liệu | Nội dung |
|---|---|
| Orders | Thông tin và các mốc thời gian của đơn hàng |
| Order Items | Các sản phẩm trong từng đơn hàng |
| Customers | Thông tin khách hàng |
| Sellers | Thông tin người bán |
| Products | Thông tin sản phẩm |
| Geolocation | Tọa độ địa lý theo mã ZIP |
| Payments | Thông tin thanh toán |
| Reviews | Đánh giá của khách hàng (loại khỏi đầu vào do phát sinh sau giao hàng) |
| Category Translation | Bản dịch tên danh mục sản phẩm |

Toàn bộ dữ liệu gốc được lưu trong thư mục `data/raw/` và không bị chỉnh sửa trong quá trình xử lý.

## 3. Quy trình thực hiện

Dự án được triển khai theo quy trình khép kín gồm các bước sau:

```text
Dữ liệu gốc (9 bảng Olist)
    |
    v
Tìm hiểu & Kiểm tra chất lượng dữ liệu
    |
    v
Tạo biến mục tiêu & Chia tập theo thời gian (có kiểm soát khả dụng nhãn)
    |
    v
Làm sạch dữ liệu & Xây dựng 20 đặc trưng cấp đơn hàng
    |
    v
Tổng hợp bộ dữ liệu, Kiểm tra Data Leakage & EDA (chỉ trên Train)
    |
    v
Kiểm thử dữ liệu (test_data.py)
    |
    v
Tiền xử lý bằng Pipeline, Baseline & So sánh 6 mô hình (3-fold Temporal CV + Validation)
    |
    v
Tối ưu siêu tham số, Phân tích Overfitting/Underfitting & Chốt ngưỡng trên Validation
    |
    v
Đánh giá mô hình đã chốt trên Test, giải thích mô hình và phân tích dự đoán sai
    |
    v
Đóng gói Pipeline, Công cụ dự đoán dữ liệu mới, Kiểm thử (32/32) & Báo cáo tổng hợp
```

### 3.1. Tìm hiểu dữ liệu (Data Understanding)

Đọc 9 bảng dữ liệu gốc, tìm hiểu cấu trúc, ý nghĩa các cột, khóa chính và mối quan hệ giữa các bảng trước khi thực hiện các bước xử lý tiếp theo.

### 3.2. Kiểm tra chất lượng dữ liệu (Data Quality Assessment)

Kiểm tra số lượng dữ liệu, kiểu dữ liệu, giá trị thiếu, dữ liệu trùng lặp, giá trị ngoại lệ và các lỗi logic nghiệp vụ. Kết quả kiểm tra được lưu dưới dạng CSV trong `reports/data_quality/`.

### 3.3. Tạo biến mục tiêu và chia tập dữ liệu

Chỉ lựa chọn các đơn hàng đã giao thành công (`delivered`) và có thông tin thời gian hợp lệ để xây dựng bộ dữ liệu có nhãn. Biến `late_delivery` được tạo bằng cách so sánh ngày giao hàng thực tế với ngày giao hàng dự kiến.

Dữ liệu được chia thành Train, Validation và Test theo thứ tự thời gian, với tỷ lệ mục tiêu ban đầu là 70% - 15% - 15%. Các đơn hàng chưa có nhãn tại thời điểm bắt đầu giai đoạn tiếp theo được loại bỏ khỏi tập Train hoặc Validation để hạn chế rò rỉ thông tin tương lai.

### 3.4. Làm sạch dữ liệu (Data Cleaning)

Các công việc chính bao gồm:

- Loại bỏ những bản ghi trùng lặp.
- Chuyển các giá trị không hợp lệ thành giá trị thiếu.
- Chuẩn hóa mã ZIP thành chuỗi gồm 5 chữ số.
- Loại bỏ các bản ghi tọa độ địa lý không hợp lệ.
- Giữ lại các giá trị thiếu hợp lệ để xử lý trong giai đoạn Preprocessing.

Ở bước này, dữ liệu chưa được điền giá trị thiếu bằng thống kê, chuẩn hóa thang đo hoặc mã hóa biến phân loại.

### 3.5. Xây dựng đặc trưng (Feature Engineering)

Chuyển đổi thông tin từ nhiều bảng dữ liệu thành các đặc trưng cấp đơn hàng phục vụ mô hình. Mỗi dòng trong bộ dữ liệu cuối cùng đại diện cho một đơn hàng, với tổng cộng 20 đặc trưng chia thành 4 nhóm:

| Nhóm đặc trưng | Số lượng | Nội dung |
|---|---:|---|
| Thời gian | 5 | Thời gian xác nhận, thời hạn giao hàng dự kiến, thứ, giờ và cuối tuần |
| Sản phẩm | 7 | Số lượng sản phẩm, giá trị, phí vận chuyển, khối lượng, thể tích và người bán |
| Địa lý | 4 | Bang của khách hàng, khoảng cách và tỷ lệ cùng bang |
| Thanh toán | 4 | Tổng tiền, số giao dịch, phương thức và số kỳ trả góp |
| **Tổng cộng** | **20** | |

Khoảng cách địa lý giữa người bán và khách hàng được ước tính bằng công thức Haversine dựa trên tọa độ đại diện của mã ZIP. Đây là khoảng cách địa lý, không phải quãng đường vận chuyển thực tế.

### 3.6. Tổng hợp bộ dữ liệu (Build Dataset)

Kết hợp các nhóm đặc trưng thông qua `order_id`, sau đó gắn nhãn phân tập để tạo ra bộ dữ liệu hoàn chỉnh phục vụ Machine Learning. Các bước kết hợp đều kiểm tra ràng buộc khóa để tránh phình dòng hoặc trùng lặp đơn hàng.

### 3.7. Kiểm tra Data Leakage

Dự án kiểm soát hiện tượng rò rỉ dữ liệu bằng cách:

- Chia tập dữ liệu theo thời gian, không chia ngẫu nhiên.
- Không sử dụng ngày giao hàng thực tế, thời gian giao cho đơn vị vận chuyển và đánh giá của khách hàng làm đặc trưng.
- Không sử dụng ID, biến mục tiêu hoặc cột phân tập làm đầu vào mô hình.
- Kiểm tra sự trùng lặp đơn hàng giữa các tập dữ liệu và thời điểm khả dụng của nhãn Train/Validation.
- Chỉ thực hiện EDA trên tập Train.

Kết quả kiểm tra được lưu trong [reports/data_quality/leakage_checks.csv](reports/data_quality/leakage_checks.csv).

### 3.8. Khám phá dữ liệu (EDA)

Phân tích dữ liệu hoàn toàn trên tập Train gồm thống kê mô tả, dữ liệu thiếu, phân phối biến mục tiêu, độ lệch đặc trưng, so sánh đơn đúng hạn với đơn trễ, tỷ lệ trễ theo bang và ma trận tương quan. Báo cáo được lưu trong `reports/eda/` và biểu đồ trong `reports/figures/`.

### 3.9. Kiểm thử dữ liệu (Data Testing)

Thực hiện kiểm thử tự động ([tests/test_data.py](tests/test_data.py)) để đảm bảo dữ liệu có cấu trúc chính xác, đầy đủ và nhất quán trước khi chuyển sang giai đoạn huấn luyện mô hình.

### 3.10. Tiền xử lý, Pipeline và Huấn luyện cơ sở

Xây dựng `ColumnTransformer` và `Pipeline` học tham số hoàn toàn từ tập huấn luyện, xử lý mất cân bằng lớp, thiết lập mô hình nền `DummyClassifier` và so sánh 6 thuật toán qua kiểm định chéo mở rộng 3 kỳ theo thời gian trên Train và tập Validation.

### 3.11. Tối ưu hóa, Đánh giá cuối cùng, Đóng gói và Tổng hợp báo cáo

Nhóm tối ưu siêu tham số qua 3 kỳ kiểm định theo thời gian trên Train, chọn mô hình và ngưỡng phân loại trên Validation. Nhóm sử dụng cùng Pipeline đã lưu để đánh giá trên Test, giải thích kết quả và dự đoán đơn mới. Kết quả của ba giai đoạn được tổng hợp trong [báo cáo Word](reports/final_report.docx).

## 4. Cấu trúc thư mục dự án

```text
Olist_Late_Delivery_Prediction/
|
|-- data/
|   |-- raw/                         # 9 bảng CSV gốc từ Kaggle Olist
|   |-- interim/                     # Dữ liệu làm sạch & bảng đặc trưng trung gian
|   `-- processed/
|       |-- ml_dataset.csv
|       |-- train.csv
|       |-- validation.csv
|       |-- test.csv
|       `-- data_dictionary.csv
|
|-- models/
|   `-- best_model.joblib            # Pipeline đã huấn luyện & khóa (TV3)
|
|-- notebooks/
|   |-- 01_data_understanding.ipynb  # TV1: Data Engineering & EDA
|   |-- 02_data_quality.ipynb
|   |-- 03_data_splitting.ipynb
|   |-- 04_data_cleaning.ipynb
|   |-- 05_feature_engineering.ipynb
|   |-- 06_eda.ipynb
|   |-- 07_preprocessing.ipynb       # TV2: Preprocessing & Modeling
|   |-- 08_baseline.ipynb
|   |-- 09_logistic_regression.ipynb
|   |-- 10_knn.ipynb
|   |-- 11_tree_models.ipynb
|   `-- 12_model_comparison.ipynb
|
|-- scripts/
|   |-- data_loader.py               # TV1: Xử lý dữ liệu & kiểm tra Leakage
|   |-- data_quality.py
|   |-- data_splitting.py
|   |-- data_cleaning.py
|   |-- feature_engineering.py
|   |-- build_dataset.py
|   |-- data_dictionary.py
|   |-- leakage_checks.py
|   |-- config.py                    # TV2: Tiền xử lý & huấn luyện cơ sở
|   |-- preprocessing.py
|   |-- baseline.py
|   |-- train.py
|   |-- model_comparison.py
|   |-- tv2_modeling.py
|   |-- model_tuning.py              # TV3: Tối ưu, đánh giá, giải thích & dự đoán
|   |-- evaluate.py
|   |-- model_interpretation.py
|   `-- predict.py
|
|-- reports/
|   |-- data_quality/                # Báo cáo chất lượng & Data Leakage (TV1)
|   |-- eda/                         # Bảng tổng hợp EDA trên Train (TV1)
|   |-- figures/                     # 8 biểu đồ EDA & logo trường (ou_logo.png)
|   |-- modeling/                    # 7 biểu đồ & 3 bảng gốc notebook 12 (TV2)
|   |-- evaluation/                  # 5 biểu đồ đánh giá & giải thích Giai đoạn 3 (TV3)
|   |   |-- 01_tuning_overfitting_comparison.png
|   |   |-- 02_validation_threshold_optimization.png
|   |   |-- 03_final_test_evaluation.png
|   |   |-- 04_feature_importance.png
|   |   `-- 05_error_analysis_and_drift.png
|   |-- metrics/                     # Toàn bộ chỉ số chuẩn hóa (TV2 + TV3)
|   |   |-- input_checks.csv
|   |   |-- class_balance.csv
|   |   |-- baseline_metrics.csv
|   |   |-- model_comparison.csv
|   |   |-- folds.csv
|   |   |-- temporal_cv.csv
|   |   |-- tuning_results.csv
|   |   |-- best_params.json
|   |   |-- final_metrics.csv
|   |   |-- confusion_matrix.csv
|   |   |-- predictions.csv
|   |   |-- feature_importance.csv
|   |   `-- error_analysis.csv
|   |-- final_report.docx            # Báo cáo Word tổng hợp toàn nhóm (TV1)
|   |-- report_tv2.docx              # Báo cáo Giai đoạn 2 (TV2)
|   |-- report_tv3.docx              # Báo cáo Giai đoạn 3 (TV3)
|   `-- project_checklist.md         # Checklist & nhật ký kiểm chứng dự án (TV3)
|
|-- tests/
|   |-- test_data.py                 # 10 kiểm thử dữ liệu (TV1)
|   |-- test_tv2.py                  # 9 kiểm thử pipeline & baseline (TV2)
|   `-- test_predict.py              # 13 kiểm thử dự đoán & CLI (TV3)
|
|-- bao_cao_thanh_vien_1.md
|-- bao_cao_thanh_vien_2.md
|-- bao_cao_thanh_vien_3.md
|-- .gitignore
|-- requirements.txt
`-- README.md
```

### Ý nghĩa các thư mục

| Thư mục | Chức năng |
|---|---|
| `data/raw/` | Lưu dữ liệu gốc (9 bảng CSV Olist) |
| `data/interim/` | Lưu dữ liệu đã làm sạch và các bảng đặc trưng trung gian |
| `data/processed/` | Lưu bộ dữ liệu hoàn chỉnh (`train`, `validation`, `test`, `ml_dataset`, `data_dictionary`) |
| `models/` | Lưu đối tượng `sklearn.pipeline.Pipeline` đã huấn luyện và khóa (`best_model.joblib`) |
| `notebooks/` | Trình bày quá trình phân tích dữ liệu (01–06) và huấn luyện mô hình cơ sở (07–12) |
| `scripts/` | Chứa 18 mã nguồn Python có thể chạy trực tiếp cho cả 3 giai đoạn |
| `reports/data_quality/` | Lưu báo cáo kiểm tra chất lượng và Data Leakage |
| `reports/eda/` | Lưu các kết quả phân tích khám phá dữ liệu trên tập Train |
| `reports/figures/` | Lưu 8 biểu đồ trực quan hóa EDA và logo bìa báo cáo (`ou_logo.png`) |
| `reports/modeling/` | Lưu 7 biểu đồ và 3 bảng gốc từ notebook 12 của Thành viên 2 |
| `reports/evaluation/` | Lưu 5 biểu đồ PNG Giai đoạn 3 (Tuning/Overfitting, Ngưỡng, Đánh giá Test, Feature Importance, Lỗi & Drift) |
| `reports/metrics/` | Lưu toàn bộ 13 tệp chỉ số kiểm định, tối ưu, đánh giá Test, giải thích mô hình và ngưỡng chốt |
| `reports/*.docx` | Lưu báo cáo Word của Thành viên 2, Thành viên 3 và báo cáo tổng hợp toàn nhóm (`final_report.docx`) |
| `tests/` | Chứa 32 bài kiểm thử tự động (`unittest`) cho dữ liệu, pipeline và dự đoán |

Notebooks được sử dụng để theo dõi, trình bày và phân tích từng công đoạn. Scripts được sử dụng để tự động chạy lại quy trình xử lý, huấn luyện, tối ưu và dự đoán mà không cần mở từng notebook.

## 5. Chức năng của các file Python

| File | Giai đoạn | Chức năng |
|---|---|---|
| [scripts/data_loader.py](scripts/data_loader.py) | TV1 | Đọc và kiểm tra khả năng tải 9 bảng dữ liệu gốc |
| [scripts/data_quality.py](scripts/data_quality.py) | TV1 | Kiểm tra chất lượng dữ liệu và xuất báo cáo |
| [scripts/data_splitting.py](scripts/data_splitting.py) | TV1 | Tạo biến mục tiêu, đặc trưng thời gian và chia tập theo thời gian |
| [scripts/data_cleaning.py](scripts/data_cleaning.py) | TV1 | Làm sạch các bảng dữ liệu theo quy tắc cố định |
| [scripts/feature_engineering.py](scripts/feature_engineering.py) | TV1 | Xây dựng đặc trưng sản phẩm, địa lý và thanh toán |
| [scripts/build_dataset.py](scripts/build_dataset.py) | TV1 | Kết hợp đặc trưng và xuất bộ dữ liệu hoàn chỉnh |
| [scripts/data_dictionary.py](scripts/data_dictionary.py) | TV1 | Tạo từ điển mô tả đủ 24 cột dữ liệu |
| [scripts/leakage_checks.py](scripts/leakage_checks.py) | TV1 | Kiểm tra và ghi nhận các vấn đề liên quan đến Data Leakage |
| [tests/test_data.py](tests/test_data.py) | TV1 | Kiểm thử tính hợp lệ và nhất quán của dữ liệu (10 test) |
| [scripts/config.py](scripts/config.py) | TV2 | Khai báo đường dẫn, 20 đặc trưng, nhãn, số kỳ CV và seed |
| [scripts/preprocessing.py](scripts/preprocessing.py) | TV2 | Kiểm tra dữ liệu, tạo Pipeline mới, cân bằng lớp và chia kỳ CV thời gian |
| [scripts/baseline.py](scripts/baseline.py) | TV2 | Đánh giá mô hình cơ sở `DummyClassifier` |
| [scripts/train.py](scripts/train.py) | TV2 | Huấn luyện 6 mô hình trên Train CV/Validation và xuất biểu đồ |
| [scripts/model_comparison.py](scripts/model_comparison.py) | TV2 | Tính chỉ số, đối chiếu ma trận nhầm lẫn và tổng hợp bảng so sánh |
| [scripts/tv2_modeling.py](scripts/tv2_modeling.py) | TV2 | Bí danh chạy lại quy trình huấn luyện của Thành viên 2 |
| [tests/test_tv2.py](tests/test_tv2.py) | TV2 | Kiểm thử hợp đồng dữ liệu, Pipeline và baseline (9 test) |
| [scripts/model_tuning.py](scripts/model_tuning.py) | TV3 | Kiểm tra tái lập TV2, tối ưu siêu tham số (CV thời gian), phân tích Overfitting/Underfitting, chốt mô hình/ngưỡng (`best_params.json`) và lưu `models/best_model.joblib` |
| [scripts/evaluate.py](scripts/evaluate.py) | TV3 | Nạp Pipeline và ngưỡng đã lưu để đánh giá trên Test. Xuất `final_metrics.csv`, `confusion_matrix.csv`, `predictions.csv` khi chạy không kèm `--no-export`. |
| [scripts/model_interpretation.py](scripts/model_interpretation.py) | TV3 | Giải thích Feature Importance (Odds Ratio, Permutation Importance), phân tích lỗi theo phân khúc, vẽ 5 biểu đồ PNG và xuất `reports/report_tv3.docx` |
| [scripts/predict.py](scripts/predict.py) | TV3 | Nạp Pipeline + ngưỡng chốt (kiểm tra SHA-256), chuẩn hóa 20 đặc trưng và dự đoán dữ liệu mới qua API/CLI |
| [tests/test_predict.py](tests/test_predict.py) | TV3 | Kiểm thử toàn diện chức năng nạp mô hình, dự đoán, biên ngưỡng và CLI (13 test) |

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Yêu cầu môi trường

- Python 3.12 hoặc 3.13. Nhóm đã chạy đủ 32 bài kiểm thử, đánh giá trên Test và dự đoán ba đơn mẫu trên Windows 11 với Python 3.12.10, pandas 3.1.2 và scikit-learn 1.9.1.
- Visual Studio Code hoặc Jupyter Notebook.
- Các thư viện được khai báo trong [requirements.txt](requirements.txt) (giữ cố định `scikit-learn==1.9.1` và `joblib==1.6.0` để nạp đúng [models/best_model.joblib](models/best_model.joblib)).

### 6.2. Chuẩn bị dữ liệu

Tải bộ dữ liệu Olist từ Kaggle, giải nén và đặt đầy đủ 9 file CSV gốc vào thư mục `data/raw/`.

### 6.3. Tạo môi trường ảo

Mở Terminal tại thư mục gốc của dự án:

```powershell
py -3.12 -m venv .venv3.12
```

Đảm bảo lệnh trên sử dụng Python 3.12 (hoặc 3.13 tương thích). Nếu đã có môi trường ảo phù hợp thì không cần tạo lại.

Kích hoạt môi trường ảo trên Windows:

```powershell
.\.venv3.12\Scripts\Activate.ps1
```

Cài đặt các thư viện cần thiết:

```powershell
python -m pip install -r requirements.txt
```

### 6.4. Chạy quy trình xử lý dữ liệu (Giai đoạn 1)

Chạy lần lượt các lệnh sau theo đúng thứ tự:

```powershell
python scripts/data_loader.py
python scripts/data_quality.py
python scripts/data_splitting.py
python scripts/data_cleaning.py
python scripts/feature_engineering.py
python scripts/build_dataset.py
python scripts/data_dictionary.py
python scripts/leakage_checks.py
python tests/test_data.py
```

Nếu một bước phát sinh lỗi, cần xử lý lỗi trước khi chạy bước tiếp theo. Các script sẽ tự động tạo hoặc cập nhật những file dữ liệu và báo cáo tương ứng (lưu ý: chạy lại script có thể ghi đè các file đầu ra hiện có).

### 6.5. Chạy phân tích EDA

Sau khi chạy thành công các script ở mục 6.4:

1. Mở [notebooks/06_eda.ipynb](notebooks/06_eda.ipynb).
2. Chọn Kernel thuộc môi trường Python đã cài đặt.
3. Đảm bảo thư mục làm việc của notebook là `notebooks/`.
4. Chọn **Restart Kernel and Run All**.
5. Lưu notebook.

Các báo cáo trong `reports/eda/` và biểu đồ trong `reports/figures/` sẽ được tự động tạo lại.

### 6.6. Đánh giá mô hình đã lưu và chạy demo

Khi đã có dữ liệu trong `data/processed/`, mô hình trong `models/best_model.joblib` và các tệp trong `reports/metrics/`, chạy hai lệnh sau từ thư mục gốc. Cả hai lệnh đều dùng Pipeline đã lưu và giữ nguyên các tệp kết quả.

```powershell
python scripts/evaluate.py --no-export
python scripts/predict.py --demo
```

Lệnh đầu đánh giá trên Test. Lệnh thứ hai dự đoán ba đơn mẫu. Hai lệnh dùng cùng ngưỡng đã chọn trên Validation. Xem mục 11.5 để dự đoán từ CSV hoặc JSON.

**Các lệnh phục vụ phân tích và tạo lại báo cáo**

| Lệnh | Công dụng |
|---|---|
| `python scripts/model_comparison.py` | Đối chiếu và xuất lại các bảng so sánh của giai đoạn 2. |
| `python scripts/model_tuning.py --mode check --skip-knn` | Kiểm tra quy trình huấn luyện và so sánh mô hình, bỏ qua KNN. |
| `python scripts/model_interpretation.py --charts-only` | Vẽ lại 5 biểu đồ trong `reports/evaluation/`. |
| `python scripts/model_interpretation.py` | Cập nhật bảng phân tích, biểu đồ và báo cáo Word của TV3. |

### 6.7. Chạy toàn bộ kiểm thử tự động (32/32)

```powershell
python -m unittest discover -s tests -v
```

Lệnh trên chạy đồng thời [test_data.py](tests/test_data.py) (10 test TV1), [test_tv2.py](tests/test_tv2.py) (9 test TV2) và [test_predict.py](tests/test_predict.py) (13 test TV3).

---

## 7. Giai đoạn 1 – Kết quả xử lý dữ liệu và EDA

**Thành viên 1 · Huỳnh Hữu Phước · MSSV 2451060004 · Nhóm trưởng · Nhóm 5**

[Báo cáo Markdown TV1](bao_cao_thanh_vien_1.md) · [Từ điển dữ liệu](data/processed/data_dictionary.csv) · [Kiểm tra Data Leakage](reports/data_quality/leakage_checks.csv) · [Kiểm thử dữ liệu](tests/test_data.py)

### 7.1. Số lượng dữ liệu

| Nội dung | Số lượng |
|---|---:|
| Tổng số đơn hàng ban đầu | 99.441 |
| Đơn hàng đủ điều kiện tạo nhãn | 95.082 |
| Đơn hàng bị loại khi kiểm soát khả dụng của nhãn | 5.104 |
| Tổng số đơn hàng cuối cùng | 89.978 |
| Số đặc trưng đầu vào | 20 |
| Tổng số cột trong Dataset | 24 |

### 7.2. Kết quả chia tập

| Tập dữ liệu | Số đơn hàng | Tỷ lệ thực tế | Số đơn giao trễ | Tỷ lệ trễ |
|---|---:|---:|---:|---:|
| Train | 63.476 | 70,55% | 4.233 | 6,67% |
| Validation | 12.237 | 13,60% | 535 | 4,37% |
| Test | 14.265 | 15,85% | 617 | 4,33% |
| **Tổng cộng** | **89.978** | **100,00%** | **5.385** | **5,98%** |

Tỷ lệ thực tế khác nhẹ so với tỷ lệ mục tiêu ban đầu (70% - 15% - 15%) do quá trình kiểm soát thời điểm khả dụng của nhãn. Không có đơn hàng trùng lặp giữa ba tập dữ liệu.

### 7.3. Phân phối biến mục tiêu trên tập Train

| Trạng thái | Số đơn hàng | Tỷ lệ |
|---|---:|---:|
| Giao đúng hạn hoặc sớm (`0`) | 59.243 | 93,33% |
| Giao trễ (`1`) | 4.233 | 6,67% |

Kết quả cho thấy dữ liệu bị mất cân bằng lớp. Số đơn hàng giao trễ thấp hơn đáng kể so với số đơn hàng giao đúng hạn — đây là yếu tố trọng tâm được xử lý ở Giai đoạn 2 và Giai đoạn 3.

### 7.4. Kết quả kiểm tra và kiểm thử

| Nội dung | Kết quả |
|---|---|
| Tổng số mục trong báo cáo kiểm soát rò rỉ dữ liệu | 38 |
| Kiểm tra đạt (PASS) | 33 |
| Kiểm tra Data Leakage thất bại | 0 |
| Giả định về khả dụng của đặc trưng | 5 |
| Bài kiểm thử tự động thành công | 10/10 |

Các bài kiểm thử xác nhận cấu trúc dữ liệu, biến mục tiêu, ID, sự nhất quán giữa các tập, tính hợp lệ của đặc trưng và Data Dictionary.

## 8. Hướng dẫn sử dụng dữ liệu để huấn luyện mô hình

Các tập dữ liệu sau xử lý được lưu trong `data/processed/`:

| File | Mục đích sử dụng |
|---|---|
| `train.csv` | Huấn luyện mô hình và kiểm định theo thời gian |
| `validation.csv` | So sánh mô hình, chọn ứng viên và tối ưu ngưỡng |
| `test.csv` | Đánh giá và phân tích dự đoán sau khi đã cố định mô hình và ngưỡng |
| `ml_dataset.csv` | Bộ dữ liệu tổng hợp để tham chiếu |
| `data_dictionary.csv` | Tra cứu ý nghĩa và nguồn gốc của từng cột |

### 8.1. Cấu trúc bộ dữ liệu

Mỗi tập dữ liệu có tổng cộng 24 cột, bao gồm:

- 19 đặc trưng dạng số.
- 1 đặc trưng phân loại (`customer_state`).
- 2 cột định danh (`order_id`, `customer_id`).
- 1 biến mục tiêu (`late_delivery`).
- 1 cột thông tin phân tập (`split`).

### 8.2. Tách đặc trưng và biến mục tiêu

Ví dụ đọc tập Train từ thư mục gốc của dự án:

```python
import pandas as pd

df_train = pd.read_csv("data/processed/train.csv")

TARGET = "late_delivery"

excluded_columns = [
    "order_id",
    "customer_id",
    "late_delivery",
    "split",
]

X_train = df_train.drop(columns=excluded_columns)
y_train = df_train[TARGET]

print(X_train.shape)
print(y_train.shape)
```

Thực hiện tương tự với tập Validation và Test.

### 8.3. Những nguyên tắc cần tuân thủ

- Không chia lại dữ liệu một cách ngẫu nhiên.
- Không đưa ID, Target và Split vào đặc trưng đầu vào.
- Chỉ học các tham số tiền xử lý từ tập Train và áp dụng lại lên Validation/Test.
- Chỉ sử dụng Validation để so sánh mô hình và tối ưu ngưỡng quyết định.
- Giữ Test cho bước đánh giá cuối cùng.
- Không chỉ dựa vào Accuracy để đánh giá mô hình vì dữ liệu bị mất cân bằng lớp.

Dữ liệu bàn giao sau Giai đoạn 1 giữ lại các giá trị thiếu hợp lệ để xử lý đồng bộ bên trong Pipeline ở Giai đoạn 2.

## 9. Giới hạn và giả định của dữ liệu

Bộ dữ liệu Olist không cung cấp đầy đủ thông tin lịch sử để xác minh chính xác thời điểm khả dụng của tất cả các đặc trưng. Vì vậy, dự án sử dụng 5 giả định sau:

1. Thông tin các mục hàng, giá và phí vận chuyển đã có tại thời điểm xác nhận đơn hàng.
2. Khối lượng và kích thước sản phẩm đã được biết tại thời điểm dự đoán.
3. Thông tin địa lý được xem là dữ liệu tham chiếu tương đối cố định.
4. Thông tin thanh toán đã có tại thời điểm xác nhận đơn hàng.
5. Ngày giao hàng dự kiến đã có tại thời điểm xác nhận và không bị sửa đổi bằng thông tin tương lai.

[Báo cáo kiểm soát rò rỉ dữ liệu](reports/data_quality/leakage_checks.csv) gồm 38 mục. Trong đó, 33 kiểm tra đạt (PASS), 0 kiểm tra thất bại (FAIL) và 5 giả định (ASSUMPTION) cần thêm lịch sử cập nhật để xác minh.

Ngoài ra, bộ dữ liệu được xây dựng từ những đơn hàng đã giao thành công (`delivered`), nên mô hình không trực tiếp giải quyết bài toán dự đoán đơn hàng bị hủy hoặc không được giao.

---

## 10. Giai đoạn 2 – Tiền xử lý và huấn luyện mô hình cơ sở

**Thành viên 2 · Ngô Hoàng Long · MSSV 2451062023 · Nhóm 5**

Giai đoạn này bao gồm kiểm tra hợp đồng dữ liệu, tiền xử lý, xây dựng Pipeline, thiết lập Baseline và so sánh 6 mô hình để chọn ứng viên chuyển giao cho Giai đoạn 3 tối ưu và đánh giá trên Test.

Từ 20 đặc trưng do Thành viên 1 bàn giao, nhóm so sánh 6 cấu hình để xác định những đơn hàng cần ưu tiên theo dõi ngay khi xác nhận đơn. **Logistic Regression** đạt Average Precision (AP) cao nhất trên Validation với **0,1207**, phát hiện **372 trong 535 đơn trễ** và tạo **3.684 cảnh báo sai** ở ngưỡng mặc định.

[Báo cáo Markdown TV2](bao_cao_thanh_vien_2.md) · [Báo cáo Word TV2](reports/report_tv2.docx) · [Mã huấn luyện](scripts/train.py) · [So sánh trên Validation](reports/metrics/model_comparison.csv)

### 10.1. Dữ liệu đầu vào

Mỗi dòng đại diện cho một đơn hàng đã giao thành công. Nhãn `late_delivery` bằng `1` nếu đơn giao trễ và bằng `0` nếu giao đúng hạn hoặc sớm hơn dự kiến.

| Tập dữ liệu | Số đơn | Vai trò trong Giai đoạn 2 |
| --- | ---: | --- |
| Train | 63.476 | Huấn luyện và kiểm định chéo 3 kỳ theo thời gian |
| Validation | 12.237 | So sánh các mô hình trên cùng một giai đoạn |
| Test | 14.265 | Cô lập hoàn toàn, dành cho đánh giá cuối cùng ở Giai đoạn 3 |

Tập Train có 4.233 đơn trễ (6,67%); trên Validation tỷ lệ này giảm còn 4,37%. Vì vậy, mô hình luôn dự đoán đúng hạn vẫn đạt Accuracy 95,63% dù bỏ sót toàn bộ 535 đơn trễ. Nhóm ưu tiên **Average Precision (AP)** để đánh giá khả năng xếp các đơn trễ lên đầu danh sách qua nhiều ngưỡng cảnh báo.

### 10.2. Quy trình huấn luyện

1. **Kiểm tra dữ liệu:** Kiểm tra cấu trúc 24 cột, nhãn nhị phân và mã đơn trùng giữa hai tập; loại `order_id`, `customer_id`, `late_delivery` và `split` khỏi đầu vào mô hình.
2. **Tiền xử lý:** Với 19 biến số, điền giá trị thiếu bằng trung vị (`median`) rồi chuẩn hóa bằng `StandardScaler`. Với `customer_state`, điền giá trị phổ biến nhất (`most_frequent`) rồi mã hóa `OneHotEncoder(handle_unknown="ignore")`. Pipeline tạo 46 cột khi học trên toàn bộ Train.
3. **Xử lý mất cân bằng:** Logistic Regression và ba mô hình cây dùng `class_weight="balanced"`; KNN dùng 5 láng giềng có trọng số bằng nhau; Dummy dự đoán lớp phổ biến nhất để làm mốc so sánh.
4. **Kiểm định theo thời gian:** Chia Train thành 3 lượt kiểm định với cửa sổ huấn luyện mở rộng (`TimeSeriesSplit`). Mỗi lượt chỉ học từ các đơn đã giao trước khi kỳ kiểm định bắt đầu (ngày giao thực tế chỉ dùng để kiểm tra điều kiện này) và fit lại toàn bộ Pipeline trong từng kỳ.
5. **Đánh giá trên Validation:** Huấn luyện lại từng cấu hình trên toàn bộ Train rồi dự đoán trên Validation. Tập Test hoàn toàn không được sử dụng ở giai đoạn này.

### 10.3. Kết quả so sánh

Cột `AP trung bình` tổng hợp 3 lượt kiểm định trên Train; các cột còn lại đo trên Validation. Precision, Recall và F1 tính cho lớp giao trễ theo ngưỡng mặc định của từng mô hình.

| Mô hình | AP trung bình | AP | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0,1361 | 0,1207 | 0,7647 | 68,56% | 9,17% | 69,53% | 0,1621 |
| HistGradientBoosting | 0,1227 | 0,1114 | 0,7410 | 70,81% | 9,37% | 65,42% | 0,1639 |
| Random Forest | 0,1134 | 0,0977 | 0,7003 | 95,36% | 17,65% | 1,68% | 0,0307 |
| KNN | 0,0824 | 0,0534 | 0,5554 | 95,18% | 12,33% | 1,68% | 0,0296 |
| Decision Tree | 0,0775 | 0,0494 | 0,5356 | 89,31% | 8,31% | 14,39% | 0,1053 |
| Dummy | 0,0752 | 0,0437 | 0,5000 | 95,63% | 0,00% | 0,00% | 0,0000 |

![Average Precision trên Validation của sáu cấu hình, xếp từ cao xuống thấp](reports/modeling/comparison.png)

#### Vì sao chọn Logistic Regression?

Logistic Regression đạt AP cao nhất ở cả ba lượt kiểm định (`0,0816`, `0,1313` và `0,1955`) và tiếp tục dẫn đầu trên Validation (`0,1207`). So với HistGradientBoosting, mô hình phát hiện thêm 22 đơn trễ nhưng tạo thêm 297 cảnh báo sai; HistGradientBoosting đạt F1 cao hơn nhẹ ở ngưỡng mặc định (`0,1639` so với `0,1621`).

Với Logistic Regression ở ngưỡng mặc định, chỉ 372 trong 4.056 cảnh báo là đơn trễ thực sự (`Precision = 9,17%`) và còn bỏ sót 163 trong 535 đơn trễ — cho thấy sự cần thiết của bước tối ưu siêu tham số và tối ưu ngưỡng ở Giai đoạn 3.

[Xem ma trận nhầm lẫn, đường ROC và Precision–Recall của Logistic Regression](reports/modeling/Logistic_Regression.png)

### 10.4. Mã nguồn, Notebook và cách chạy lại riêng Giai đoạn 2

| File | Chức năng |
| --- | --- |
| [scripts/config.py](scripts/config.py) | Khai báo đường dẫn, 20 đặc trưng, nhãn, số kỳ kiểm định và hạt giống ngẫu nhiên |
| [scripts/preprocessing.py](scripts/preprocessing.py) | Kiểm tra dữ liệu, tạo Pipeline mới, thống kê lớp và xác định các kỳ kiểm định |
| [scripts/baseline.py](scripts/baseline.py) | Đánh giá `DummyClassifier` với chiến lược chọn lớp phổ biến nhất |
| [scripts/train.py](scripts/train.py) | Khởi tạo mô hình, huấn luyện và xuất bảng kết quả cùng biểu đồ |
| [scripts/model_comparison.py](scripts/model_comparison.py) | Tính chỉ số, đối chiếu với ma trận nhầm lẫn và tổng hợp kết quả |

Chạy các lệnh sau từ thư mục gốc trong môi trường đã cài [requirements.txt](requirements.txt) (cần `data/processed/train.csv`, `data/processed/validation.csv` và `data/raw/olist_orders_dataset.csv`):

```powershell
# Kiểm tra bản bàn giao TV2 (9 test, ghi vào thư mục tạm)
python -m unittest discover -s tests -p "test_tv2.py" -v

# Đối chiếu 6 bảng trong reports/metrics/ từ reports/modeling/ (không huấn luyện lại)
python scripts/model_comparison.py

# Huấn luyện lại vào thư mục riêng để đối chiếu mà không ghi đè số liệu công bố
python scripts/train.py --reports-dir reports/kiem_tra_tv2
```

Khi bỏ tùy chọn `--reports-dir`, `train.py` (hoặc bí danh cũ `scripts/tv2_modeling.py`) sẽ cập nhật cả `reports/modeling/` và `reports/metrics/`.

| Notebook | Nội dung |
| --- | --- |
| [07 · Tiền xử lý](notebooks/07_preprocessing.ipynb) | Kiểm tra dữ liệu thiếu, tỷ lệ lớp và đầu ra của pipeline |
| [08 · Baseline](notebooks/08_baseline.ipynb) | Thiết lập mốc so sánh bằng `DummyClassifier` |
| [09 · Logistic Regression](notebooks/09_logistic_regression.ipynb) | Huấn luyện hồi quy logistic với trọng số cân bằng |
| [10 · KNN](notebooks/10_knn.ipynb) | Phân loại theo đa số trong 5 láng giềng gần nhất |
| [11 · Mô hình cây](notebooks/11_tree_models.ipynb) | Đánh giá Decision Tree, Random Forest và HistGradientBoosting |
| [12 · So sánh mô hình](notebooks/12_model_comparison.ipynb) | Kiểm định theo thời gian, so sánh 6 cấu hình và xuất kết quả |

### 10.5. Bảng kết quả và biểu đồ Giai đoạn 2

| File trong `reports/metrics/` | Cách đọc |
| --- | --- |
| [input_checks.csv](reports/metrics/input_checks.csv) | Mỗi dòng là một điều kiện đã kiểm tra (`PASS`) hoặc thống kê mô tả (`INFO`) |
| [class_balance.csv](reports/metrics/class_balance.csv) | Số đơn và tỷ lệ của từng lớp trên Train và Validation; trọng số lớp chỉ tính trên Train |
| [baseline_metrics.csv](reports/metrics/baseline_metrics.csv) | Chỉ số Validation và thống kê AP qua 3 kỳ của `DummyClassifier` |
| [model_comparison.csv](reports/metrics/model_comparison.csv) | Sáu cấu hình trên Validation cùng `AP_cv_mean` và `AP_cv_std` qua 3 kỳ Train |
| [folds.csv](reports/metrics/folds.csv) | Thời gian từng kỳ, số đơn huấn luyện, số đơn kiểm định và số đơn loại tạm |
| [temporal_cv.csv](reports/metrics/temporal_cv.csv) | Chi tiết 18 lượt kiểm định (6 mô hình × 3 kỳ) |

Thư mục [reports/modeling/](reports/modeling/) giữ 7 biểu đồ và 3 bảng gốc từ notebook 12.

### 10.6. Bàn giao sang Giai đoạn 3

Cấu hình ứng viên hàng đầu chuyển giao từ Giai đoạn 2 là `LogisticRegression(class_weight="balanced", max_iter=1000)` kết hợp Pipeline ở mục 10.2 (cùng hai ứng viên cây `HistGradientBoosting` và `Random Forest` để đối chiếu). Các ứng viên này đã được Thành viên 3 tiếp nhận, tối ưu siêu tham số trên Train, tối ưu ngưỡng trên Validation và đánh giá cuối cùng trên Test ở Giai đoạn 3 dưới đây.

---

## 11. Giai đoạn 3 – Tối ưu hóa, đánh giá cuối cùng và dự đoán dữ liệu mới

**Thành viên 3 · Đỗ Thành Trực · MSSV 2451062043 · Nhóm 5**

Nhóm dùng Train để tìm kiếm siêu tham số theo thời gian và Validation để so sánh các ứng viên, chọn mô hình và ngưỡng phân loại. Test được giữ độc lập với quá trình lựa chọn này.

[Báo cáo Markdown TV3](bao_cao_thanh_vien_3.md) · [Báo cáo Word TV3](reports/report_tv3.docx) · [Checklist dự án](reports/project_checklist.md) · [Pipeline đã lưu](models/best_model.joblib) · [Cấu hình & ngưỡng chốt](reports/metrics/best_params.json) · [Kết quả cuối cùng](reports/metrics/final_metrics.csv) · [Mã dự đoán](scripts/predict.py)

### 11.1. Tối ưu siêu tham số & Phân tích Overfitting/Underfitting

Quá trình tối ưu thực hiện trên 3 kỳ kiểm định chéo mở rộng theo thời gian của `Train` (`63.476` đơn, không dùng `Validation` và `Test`), tổng cộng **68 cấu hình × 3 kỳ = 204 lượt fit**:

| Họ mô hình | Phương pháp | Số cấu hình | Số lượt fit | `cv_AP_mean` tốt nhất | Cải thiện so với TV2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic Regression | `GridSearchCV` | 40 | 120 | 0,1384 | +0,0023 |
| HistGradientBoosting | `RandomizedSearchCV` | 16 | 48 | 0,1275 | +0,0048 |
| Random Forest | `RandomizedSearchCV` | 12 | 36 | 0,1290 | +0,0157 |

Toàn bộ 68 cấu hình được đối chiếu thêm giữa điểm `Train` (`CV` và `Full Train`), `CV` và `Validation` trong [tuning_results.csv](reports/metrics/tuning_results.csv) (`68 × 36`), phân thành **47 Good Fit**, **12 Overfitting** và **9 Underfitting**. Các cấu hình cây sâu/boosting mạnh đều thể hiện Overfitting rõ trên `Train` so với `Validation`, trong khi `Logistic Regression` giữ được khoảng cách tổng quát hóa nhỏ và ổn định.

![So sánh tối ưu siêu tham số và chẩn đoán Overfitting/Underfitting](reports/evaluation/01_tuning_overfitting_comparison.png)

### 11.2. Chốt mô hình & Tối ưu ngưỡng trên Validation

- **Mô hình đã chọn & khóa:** `Logistic Regression` (hạng CV `#1`, `Good Fit`) với `pipeline_params = {"model__C": 0.1, "model__class_weight": null, "model__l1_ratio": 0.0, "model__solver": "lbfgs"}`, `max_iter=2000`, `random_state=42`.
- **Ngưỡng dự đoán cố định (`max_f1` trên `Validation`):** **`0,115349`** (`0.1153491273982223`, quét 12.236 mốc ngưỡng).
- **Hiệu năng trên `Validation` (`12.237` đơn, `535` đơn trễ = `4,37%`):** `AP = 0,1250`, `ROC-AUC = 0,7689`, `Accuracy = 88,20%`, `Precision = 15,07%`, `Recall = 36,64%`, `F1 = 0,2135`, `F2 = 0,2848` (`TP=196`, `FP=1.105`, `FN=339`, `TN=10.597`, `1.301` cảnh báo — giảm **70,0%** cảnh báo sai so với mốc mặc định `3.684` FP của TV2).
- **Nguyên tắc cô lập:** Toàn bộ Pipeline và ngưỡng được cố định trong [best_params.json](reports/metrics/best_params.json) với `locked_pipeline_spec.test_set_touched = false` trước khi mở tập `Test`.

![Đường cong tối ưu ngưỡng phân loại trên tập Validation](reports/evaluation/02_validation_threshold_optimization.png)

### 11.3. Đánh giá cuối cùng trên tập Test

Tập Test gồm 14.265 đơn được xác nhận từ 04:17:07 ngày 19/06/2018, trong đó có 617 đơn giao trễ (4,33%). Nhóm dùng `scripts/evaluate.py` để nạp [Pipeline đã huấn luyện](models/best_model.joblib), kiểm tra cấu hình và ngưỡng trong [best_params.json](reports/metrics/best_params.json), sau đó đánh giá trên Test. Bảng dưới đây lấy từ [final_metrics.csv](reports/metrics/final_metrics.csv).

| Tập dữ liệu | Mô hình | Số đơn | Tỷ lệ trễ | Ngưỡng | AP | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | Cảnh báo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | Logistic Regression | 63.476 | 6,67% | 0,1153 | 0,1430 | 0,6848 | 84,17% | 15,92% | 32,08% | 0,2128 | 0,2667 | 8.531 |
| Validation | Logistic Regression | 12.237 | 4,37% | 0,1153 | 0,1250 | 0,7689 | 88,20% | 15,07% | 36,64% | 0,2135 | 0,2848 | 1.301 |
| **Test (cuối)** | **Logistic Regression** | **14.265** | **4,33%** | **0,1153** | **0,0812** | **0,6687** | **75,68%** | **6,89%** | **36,95%** | **0,1162** | **0,1974** | **3.308** |
| Test (baseline) | Dummy (Baseline) | 14.265 | 4,33% | 0,5000 | 0,0433 | 0,5000 | 95,67% | 0,00% | 0,00% | 0,0000 | 0,0000 | 0 |

Trên Test, AP của mô hình đạt **0,0812**, gấp **1,88 lần** Dummy. Mô hình phát hiện **228/617 đơn trễ** (Recall 36,95%). Trong 3.308 cảnh báo có 3.080 cảnh báo sai. Precision đạt 6,89%, cao hơn tỷ lệ trễ chung 4,33% nhưng vẫn thấp, nên cần cân nhắc nguồn lực kiểm tra đơn hàng khi sử dụng cảnh báo.

![Đánh giá cuối cùng trên tập Test: Confusion Matrix, ROC Curve và Precision-Recall Curve](reports/evaluation/03_final_test_evaluation.png)

### 11.4. Giải thích Feature Importance, Phân tích lỗi & Hạn chế

- **Đặc trưng quan trọng nhất** ([feature_importance.csv](reports/metrics/feature_importance.csv), 46 biến sau mã hóa):
  - Theo độ lớn hệ số chuẩn hóa: `customer_state_AL` (`+0,9092`, OR `2,48`), `customer_state_PR` (`-0,6563`), `customer_state_MG` (`-0,6454`), `promised_days` (`-0,6246`, OR `0,54`), `customer_state_SP` (`-0,5476`), `customer_state_DF` (`-0,5187`), `customer_state_RJ` (`+0,4230`, OR `1,53`), `customer_state_MA` (`+0,4020`, OR `1,49`) và `same_state_ratio` (`-0,3081`).
  - Theo Permutation Importance: `promised_days` gây sụt giảm AP mạnh nhất trên cả `Validation` (`-0,0575`) lẫn `Test` (`-0,0406`).

![Giải thích Feature Importance theo hệ số chuẩn hóa và Permutation Importance](reports/evaluation/04_feature_importance.png)

- **Phân tích lỗi & dịch chuyển phân phối theo thời gian** ([error_analysis.csv](reports/metrics/error_analysis.csv), 42 phân khúc):
  - Từ Validation sang Test, `promised_days` trung bình giảm từ 24,22 xuống 18,78 ngày (22,5%). Tỷ lệ trễ thực tế lần lượt là 4,37% và 4,33%. Cùng thời gian đó, xác suất dự đoán trung bình tăng từ 0,0626 lên 0,0906 và tỷ lệ cảnh báo tăng từ 10,63% lên 23,19%. Sự thay đổi thời hạn dự kiến có thể góp phần giải thích chênh lệch này, nhưng dữ liệu chưa đủ để kết luận về nguyên nhân.
  - **Cảnh báo sai (FP).** Có 2.034 trong 3.080 cảnh báo sai (66,0%) thuộc các tuyến liên bang từ 500 km trở lên.
  - **Đơn trễ bị bỏ sót (FN).** Có 322 trong 389 đơn bị bỏ sót (82,8%) thuộc tuyến nội bang. Trung vị `promised_days` của toàn bộ nhóm FN là 8 ngày.
  - **Khoảng cách vận chuyển.** Nhóm 52 đơn liên bang thiếu tọa độ không có đủ dữ liệu để tính cự ly trung bình. Bảng 13 trong báo cáo Word dùng dấu “—” cho giá trị này.

![Phân bố lỗi FP/FN theo tuyến vận chuyển và dịch chuyển phân phối promised_days](reports/evaluation/05_error_analysis_and_drift.png)

- **Hạn chế:** mô hình tuyến tính chưa nắm bắt tương tác phi tuyến, không có dữ liệu vận hành theo thời gian thực (quá tải hãng vận chuyển, thời tiết, thời gian lấy hàng), chỉ xét đơn đã giao thành công và không tối ưu lại theo `Test`. Chi tiết đầy đủ được trình bày trong [report_tv3.docx](reports/report_tv3.docx) và [final_report.docx](reports/final_report.docx).

### 11.5. Lưu hiện vật & Sử dụng chức năng dự đoán dữ liệu mới

- **Pipeline đã lưu:** [models/best_model.joblib](models/best_model.joblib) (`sklearn.pipeline.Pipeline` gồm `['prep', 'model']`, `2.963` bytes, nén `joblib` mức `3`, `SHA-256: ff2f98b2bdc59179ab66fd12c7b2121f3121c9abc6854be4f1fb024bac385ec3`).
- **Siêu dữ liệu & ngưỡng:** [reports/metrics/best_params.json](reports/metrics/best_params.json) chứa khóa `saved_model_artifact` lưu đường dẫn tương đối, SHA-256, danh sách 20 đặc trưng, ngưỡng chốt `0.1153491273982223` và phiên bản môi trường.
- **Dự đoán qua CLI ([scripts/predict.py](scripts/predict.py)):**

```powershell
# Chạy minh họa trên 3 đơn giả lập (không ghi tệp)
python scripts/predict.py --demo

# Dự đoán theo lô từ tệp CSV mới (chỉ cần 20 đặc trưng, tùy chọn order_id/customer_id)
python scripts/predict.py --input new_orders.csv --output predictions_new.csv

# Dự đoán từ chuỗi JSON hoặc tệp JSON
python scripts/predict.py --json single_order.json
```

- **Dự đoán qua Python API:**

```python
from scripts.predict import load_predictor, predict_one, predict_dataframe

predictor = load_predictor()  # tự động kiểm tra toàn vẹn SHA-256
# result = predict_one(order_dict, predictor=predictor)
# result_df = predict_dataframe(new_orders_df, predictor=predictor)
```

### 11.6. Tổng hợp tệp đầu ra Giai đoạn 3

| Tệp | Nội dung |
| --- | --- |
| [scripts/model_tuning.py](scripts/model_tuning.py) | Kiểm tra tái lập TV2, tối ưu CV, phân tích fit, chốt & lưu Pipeline |
| [scripts/evaluate.py](scripts/evaluate.py) | Đánh giá cuối cùng trên Test và kiểm định chéo 3 CSV kết quả |
| [scripts/model_interpretation.py](scripts/model_interpretation.py) | Feature Importance, phân tích lỗi, vẽ 5 biểu đồ PNG và xuất báo cáo Word TV3 |
| [scripts/predict.py](scripts/predict.py) | Chức năng dự đoán dữ liệu mới theo ngưỡng chốt (API & CLI) |
| [tests/test_predict.py](tests/test_predict.py) | 13 kiểm thử tự động cho toàn bộ chức năng dự đoán |
| [models/best_model.joblib](models/best_model.joblib) | Pipeline đã huấn luyện & khóa (`2.963` bytes) |
| [reports/metrics/tuning_results.csv](reports/metrics/tuning_results.csv) | Kết quả 68 cấu hình × 36 cột (CV, Full Train, Val, Fit status) |
| [reports/metrics/best_params.json](reports/metrics/best_params.json) | Siêu tham số, ngưỡng chốt và siêu dữ liệu `saved_model_artifact` |
| [reports/metrics/final_metrics.csv](reports/metrics/final_metrics.csv) | Chỉ số tổng hợp Train, Validation, Test và Dummy Test (`4 × 22`) |
| [reports/metrics/confusion_matrix.csv](reports/metrics/confusion_matrix.csv) | Ma trận nhầm lẫn chi tiết trên Test (`4 × 11`) |
| [reports/metrics/predictions.csv](reports/metrics/predictions.csv) | Kết quả dự đoán và xếp hạng rủi ro `14.265` đơn Test (`14.265 × 10`) |
| [reports/metrics/feature_importance.csv](reports/metrics/feature_importance.csv) | Hệ số, Odds Ratio và Permutation Importance (`46 × 14`) |
| [reports/metrics/error_analysis.csv](reports/metrics/error_analysis.csv) | Phân tích lỗi theo 5 chiều và dịch chuyển phân phối (`42 × 20`) |
| [reports/evaluation/01_tuning_overfitting_comparison.png](reports/evaluation/01_tuning_overfitting_comparison.png) | Biểu đồ so sánh `Train`/`CV`/`Validation AP` & 68 cấu hình Overfitting/Underfitting |
| [reports/evaluation/02_validation_threshold_optimization.png](reports/evaluation/02_validation_threshold_optimization.png) | Đường cong `Precision`/`Recall`/`F1`/`F2` theo ngưỡng & mốc chốt `0,115349` |
| [reports/evaluation/03_final_test_evaluation.png](reports/evaluation/03_final_test_evaluation.png) | 3 hình ghép Test: Confusion Matrix, ROC (`AUC=0,6687`), PR (`AP=0,0812` vs `0,0433`) |
| [reports/evaluation/04_feature_importance.png](reports/evaluation/04_feature_importance.png) | Biểu đồ thanh ngang Top `β`/Odds Ratio và Top Permutation Importance |
| [reports/evaluation/05_error_analysis_and_drift.png](reports/evaluation/05_error_analysis_and_drift.png) | Phân bố lỗi `FP`/`FN` theo tuyến và dịch chuyển phân phối `promised_days` |
| [bao_cao_thanh_vien_3.md](bao_cao_thanh_vien_3.md) | Báo cáo Markdown tổng kết Giai đoạn 3 và xác nhận bàn giao cho nhóm |
| [reports/report_tv3.docx](reports/report_tv3.docx) | Báo cáo Word tổng hợp Giai đoạn 3 của Thành viên 3 |
| [reports/project_checklist.md](reports/project_checklist.md) | Checklist 32 hạng mục và nhật ký kiểm chứng chạy lại toàn dự án |

---

## 12. Phân công công việc

| Thành viên | MSSV | Vai trò | Trách nhiệm chính |
|---|---|---|---|
| Huỳnh Hữu Phước | `2451060004` | Nhóm trưởng (TV1) | Tìm hiểu, kiểm tra chất lượng và làm sạch dữ liệu; tạo nhãn và chia tập theo thời gian; xây dựng 20 đặc trưng, kiểm tra Data Leakage, EDA, kiểm thử dữ liệu và tổng hợp báo cáo Word toàn nhóm ([final_report.docx](reports/final_report.docx)) |
| Ngô Hoàng Long | `2451062023` | Thành viên 2 (TV2) | Kiểm tra dữ liệu đầu vào; xây dựng Pipeline tiền xử lý và xử lý mất cân bằng lớp; xây dựng Baseline; huấn luyện và so sánh 6 mô hình qua 3-fold Temporal CV & Validation; thiết kế slide thuyết trình |
| Đỗ Thành Trực | `2451062043` | Thành viên 3 (TV3) | Kiểm tra tái lập Pipeline; tối ưu siêu tham số và ngưỡng dự đoán; phân tích Overfitting/Underfitting; đánh giá cuối cùng trên Test; giải thích mô hình, phân tích lỗi; đóng gói Pipeline, xây dựng và kiểm thử chức năng dự đoán; hoàn thiện tài liệu và kiểm chứng khả năng tái lập |



## 13. Tiến độ dự án

### Giai đoạn 1: Data Engineering & EDA (TV1) — Hoàn thành

- [x] Tìm hiểu dữ liệu 9 bảng Olist.
- [x] Kiểm tra chất lượng dữ liệu.
- [x] Tạo biến mục tiêu và chia tập theo thời gian có kiểm soát khả dụng nhãn.
- [x] Làm sạch dữ liệu theo quy tắc cố định.
- [x] Xây dựng 20 đặc trưng cấp đơn hàng và tổng hợp Dataset.
- [x] Kiểm soát rò rỉ dữ liệu (38 mục gồm 33 PASS, 0 FAIL và 5 ASSUMPTION) và xây dựng Data Dictionary.
- [x] Phân tích khám phá dữ liệu (EDA trên tập Train).
- [x] Hoàn thiện mã nguồn Python và kiểm thử dữ liệu (`10/10` đạt).

### Giai đoạn 2: Preprocessing & Model Training (TV2) — Hoàn thành

- [x] Kiểm tra hợp đồng dữ liệu đầu vào và thống kê mất cân bằng lớp.
- [x] Xây dựng Pipeline tiền xử lý (`ColumnTransformer` + `Pipeline`).
- [x] Xây dựng mô hình cơ sở (`DummyClassifier`).
- [x] Huấn luyện, kiểm định 3-fold Temporal CV và so sánh 6 mô hình trên Validation (`9/9` kiểm thử đạt).

### Giai đoạn 3: Model Optimization, Evaluation & Prediction (TV3) — Hoàn thành

- [x] Kiểm tra tái lập Pipeline TV2 & thiết lập tìm kiếm siêu tham số.
- [x] Tối ưu siêu tham số bằng CV mở rộng theo thời gian trên Train (`68` cấu hình × `3` kỳ = `204` lượt fit).
- [x] Phân tích Overfitting / Underfitting qua Train, CV và Validation (`47 Good Fit`, `12 Overfitting`, `9 Underfitting`).
- [x] Chọn mô hình (`Logistic Regression`, `C=0,1`), tối ưu ngưỡng trên Validation (`0,115349`) và cố định Pipeline trước khi mở Test.
- [x] Đánh giá mô hình đã lưu trên Test, xuất chỉ số, ma trận nhầm lẫn và dự đoán cho từng đơn.
- [x] Giải thích Feature Importance, phân tích lỗi, xuất 5 biểu đồ PNG và [reports/report_tv3.docx](reports/report_tv3.docx).
- [x] Lưu Pipeline đã huấn luyện ([models/best_model.joblib](models/best_model.joblib)) và thông tin ngưỡng ([reports/metrics/best_params.json](reports/metrics/best_params.json)).
- [x] Xây dựng chức năng dự đoán dữ liệu mới ([scripts/predict.py](scripts/predict.py)) và kiểm thử tự động (`13/13` đạt).
- [x] Hoàn thiện `README.md`, `requirements.txt`, [bao_cao_thanh_vien_3.md](bao_cao_thanh_vien_3.md) và [reports/project_checklist.md](reports/project_checklist.md).

### Giai đoạn 4: Báo cáo tổng hợp & Thuyết trình — Đang hoàn thiện

- [x] Tổng hợp báo cáo Word toàn nhóm ([reports/final_report.docx](reports/final_report.docx) — TV1).
- [ ] Hoàn thiện slide thuyết trình (`presentation/final_presentation.pptx` — TV2).

## 14. Tổng kết

Dự án **Olist Late Delivery Prediction** đã hoàn thành trọn vẹn quy trình Khoa học dữ liệu & Học máy từ dữ liệu thô đến mô hình đóng gói sẵn sàng dự đoán:

- **Dữ liệu và kiểm soát rò rỉ.** Nhóm xây dựng 20 đặc trưng cho 89.978 đơn hàng, chia theo thời gian thành Train (63.476), Validation (12.237) và Test (14.265). Báo cáo ghi nhận 33 kiểm tra đạt, 0 kiểm tra thất bại và 5 giả định về thời điểm có thông tin.
- **Mô hình tối ưu & có khả năng giải thích:** sau khi so sánh 6 mô hình cơ sở và tối ưu 68 cấu hình (`204` lượt fit) trên 3-fold Temporal CV, nhóm chốt `Logistic Regression` (`C=0,1`, `lbfgs`, `Good Fit`) kết hợp ngưỡng `0,115349` chọn trên Validation.
- **Hiệu quả trên Test.** AP đạt 0,0812 (gấp 1,88 lần Dummy), ROC-AUC đạt 0,6687, Precision đạt 6,89% và Recall đạt 36,95%. Số cảnh báo sai còn cao, đặc biệt trên các tuyến liên bang từ 500 km trở lên.
- **Tái lập, kiểm thử & tài liệu hóa:** Pipeline được đóng gói với xác thực `SHA-256` cùng công cụ dự đoán API/CLI, toàn bộ **32/32** bài kiểm thử tự động đạt yêu cầu và báo cáo tổng hợp toàn nhóm đã hoàn thiện tại [reports/final_report.docx](reports/final_report.docx).
