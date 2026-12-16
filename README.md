# Olist Late Delivery Prediction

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
| Reviews | Đánh giá của khách hàng |
| Category Translation | Bản dịch tên danh mục sản phẩm |

Toàn bộ dữ liệu gốc được lưu trong thư mục `data/raw/` và không bị chỉnh sửa trong quá trình xử lý.

## 3. Quy trình thực hiện

Dự án được triển khai theo quy trình sau:

```text
Dữ liệu gốc
    |
    v
Tìm hiểu dữ liệu
    |
    v
Kiểm tra chất lượng dữ liệu
    |
    v
Tạo biến mục tiêu và chia tập theo thời gian
    |
    v
Làm sạch dữ liệu
    |
    v
Xây dựng đặc trưng
    |
    v
Tổng hợp bộ dữ liệu
    |
    v
Kiểm tra Data Leakage và khám phá dữ liệu
    |
    v
Kiểm thử và bàn giao dữ liệu
    |
    v
Tiền xử lý và huấn luyện mô hình
    |
    v
Đánh giá, tối ưu và ứng dụng mô hình
```

### 3.1. Tìm hiểu dữ liệu (Data Understanding)

Đọc 9 bảng dữ liệu gốc, tìm hiểu cấu trúc, ý nghĩa các cột, khóa chính và mối quan hệ giữa các bảng.

Mục đích là hiểu rõ dữ liệu trước khi thực hiện các bước xử lý tiếp theo.

### 3.2. Kiểm tra chất lượng dữ liệu (Data Quality Assessment)

Kiểm tra số lượng dữ liệu, kiểu dữ liệu, giá trị thiếu, dữ liệu trùng lặp, giá trị ngoại lệ và các lỗi logic nghiệp vụ.

Kết quả kiểm tra được lưu dưới dạng CSV trong `reports/data_quality/`.

### 3.3. Tạo biến mục tiêu và chia tập dữ liệu

Chỉ lựa chọn các đơn hàng đã giao thành công và có thông tin thời gian hợp lệ để xây dựng bộ dữ liệu có nhãn.

Biến `late_delivery` được tạo bằng cách so sánh ngày giao hàng thực tế với ngày giao hàng dự kiến.

Dữ liệu được chia thành Train, Validation và Test theo thứ tự thời gian, với tỷ lệ mục tiêu ban đầu là 70% - 15% - 15%.

Các đơn hàng chưa có nhãn tại thời điểm bắt đầu giai đoạn tiếp theo được loại bỏ khỏi tập Train hoặc Validation để hạn chế rò rỉ thông tin tương lai.

### 3.4. Làm sạch dữ liệu (Data Cleaning)

Các công việc chính bao gồm:

- Loại bỏ những bản ghi trùng lặp.
- Chuyển các giá trị không hợp lệ thành giá trị thiếu.
- Chuẩn hóa mã ZIP thành chuỗi gồm 5 chữ số.
- Loại bỏ các bản ghi tọa độ địa lý không hợp lệ.
- Giữ lại các giá trị thiếu hợp lệ để xử lý trong giai đoạn Preprocessing.

Ở bước này, dữ liệu chưa được điền giá trị thiếu bằng thống kê, chuẩn hóa thang đo hoặc mã hóa biến phân loại.

### 3.5. Xây dựng đặc trưng (Feature Engineering)

Chuyển đổi thông tin từ nhiều bảng dữ liệu thành các đặc trưng phục vụ mô hình.

Mỗi dòng trong bộ dữ liệu cuối cùng đại diện cho một đơn hàng.

Tổng cộng có 20 đặc trưng, được chia thành 4 nhóm:

| Nhóm đặc trưng | Số lượng | Nội dung |
|---|---:|---|
| Thời gian | 5 | Thời gian xác nhận, thời hạn giao hàng dự kiến, thứ, giờ và cuối tuần |
| Sản phẩm | 7 | Số lượng sản phẩm, giá trị, phí vận chuyển, khối lượng, thể tích và người bán |
| Địa lý | 4 | Bang của khách hàng, khoảng cách và tỷ lệ cùng bang |
| Thanh toán | 4 | Tổng tiền, số giao dịch, phương thức và số kỳ trả góp |
| **Tổng cộng** | **20** | |

Khoảng cách địa lý giữa người bán và khách hàng được ước tính bằng công thức Haversine dựa trên tọa độ đại diện của mã ZIP. Đây là khoảng cách địa lý, không phải quãng đường vận chuyển thực tế.

### 3.6. Tổng hợp bộ dữ liệu (Build Dataset)

Kết hợp các nhóm đặc trưng thông qua `order_id`.

Sau khi tổng hợp, dữ liệu được kết hợp với kết quả chia tập để tạo ra bộ dữ liệu hoàn chỉnh phục vụ Machine Learning.

Các bước kết hợp đều có kiểm tra để tránh làm tăng số dòng ngoài dự kiến hoặc tạo ra các đơn hàng trùng lặp.

### 3.7. Kiểm tra Data Leakage

Data Leakage là hiện tượng mô hình sử dụng những thông tin chưa thể biết tại thời điểm thực hiện dự đoán.

Dự án kiểm soát vấn đề này bằng cách:

- Chia tập dữ liệu theo thời gian, không chia ngẫu nhiên.
- Không sử dụng ngày giao hàng thực tế, thời gian giao cho đơn vị vận chuyển và đánh giá của khách hàng làm đặc trưng.
- Không sử dụng ID, biến mục tiêu hoặc cột phân tập làm đầu vào mô hình.
- Kiểm tra sự trùng lặp đơn hàng giữa các tập dữ liệu.
- Kiểm tra thời điểm khả dụng của nhãn Train và Validation.
- Chỉ thực hiện EDA trên tập Train.

Kết quả kiểm tra được lưu trong `reports/data_quality/leakage_checks.csv`.

### 3.8. Khám phá dữ liệu (EDA)

Phân tích dữ liệu nhằm hiểu rõ đặc điểm của các đơn hàng và mối quan hệ giữa các đặc trưng với khả năng giao hàng trễ.

Các nội dung phân tích bao gồm:

- Thống kê mô tả.
- Phân tích dữ liệu thiếu.
- Phân phối biến mục tiêu.
- Phân phối và độ lệch của các đặc trưng.
- So sánh đơn hàng giao đúng hạn và giao trễ.
- Tỷ lệ giao hàng trễ theo bang.
- Phân tích tương quan giữa các đặc trưng.
- Phát hiện các cặp đặc trưng có tương quan cao.

Báo cáo được lưu trong `reports/eda/` và biểu đồ được lưu trong `reports/figures/`.

### 3.9. Kiểm thử dữ liệu (Data Testing)

Thực hiện kiểm thử tự động để đảm bảo dữ liệu có cấu trúc chính xác, đầy đủ và nhất quán trước khi bàn giao cho giai đoạn huấn luyện mô hình.

## 4. Cấu trúc thư mục dự án

```text
Olist_Late_Delivery_Prediction/
|
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|       |-- ml_dataset.csv
|       |-- train.csv
|       |-- validation.csv
|       |-- test.csv
|       `-- data_dictionary.csv
|
|-- notebooks/
|   |-- 01_data_understanding.ipynb
|   |-- 02_data_quality.ipynb
|   |-- 03_data_splitting.ipynb
|   |-- 04_data_cleaning.ipynb
|   |-- 05_feature_engineering.ipynb
|   `-- 06_eda.ipynb
|
|-- scripts/
|   |-- data_loader.py
|   |-- data_quality.py
|   |-- data_splitting.py
|   |-- data_cleaning.py
|   |-- feature_engineering.py
|   |-- build_dataset.py
|   |-- data_dictionary.py
|   `-- leakage_checks.py
|
|-- reports/
|   |-- data_quality/
|   |-- eda/
|   `-- figures/
|
|-- tests/
|   `-- test_data.py
|
|-- .gitignore
|-- requirements.txt
`-- README.md
```

### Ý nghĩa các thư mục

| Thư mục | Chức năng |
|---|---|
| `data/raw/` | Lưu dữ liệu gốc |
| `data/interim/` | Lưu dữ liệu đã làm sạch và các bảng đặc trưng trung gian |
| `data/processed/` | Lưu bộ dữ liệu hoàn chỉnh phục vụ mô hình |
| `notebooks/` | Trình bày quá trình phân tích và xử lý theo từng bước |
| `scripts/` | Chứa mã nguồn Python có thể chạy trực tiếp |
| `reports/data_quality/` | Lưu báo cáo kiểm tra chất lượng và Data Leakage |
| `reports/eda/` | Lưu các kết quả phân tích dữ liệu |
| `reports/figures/` | Lưu các biểu đồ trực quan hóa |
| `tests/` | Chứa mã nguồn kiểm thử dữ liệu |

Notebooks được sử dụng để theo dõi, trình bày và phân tích từng công đoạn. Scripts được sử dụng để tự động chạy lại quy trình xử lý mà không cần mở từng notebook.

## 5. Chức năng của các file Python

| File | Chức năng |
|---|---|
| `data_loader.py` | Đọc và kiểm tra khả năng tải dữ liệu gốc |
| `data_quality.py` | Kiểm tra chất lượng dữ liệu và xuất báo cáo |
| `data_splitting.py` | Tạo biến mục tiêu, đặc trưng thời gian và chia tập dữ liệu |
| `data_cleaning.py` | Làm sạch các bảng dữ liệu |
| `feature_engineering.py` | Xây dựng đặc trưng sản phẩm, địa lý và thanh toán |
| `build_dataset.py` | Kết hợp đặc trưng và xuất bộ dữ liệu hoàn chỉnh |
| `data_dictionary.py` | Tạo từ điển mô tả các cột dữ liệu |
| `leakage_checks.py` | Kiểm tra và ghi nhận các vấn đề liên quan đến Data Leakage |
| `test_data.py` | Kiểm thử tính hợp lệ và nhất quán của dữ liệu |

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Yêu cầu môi trường

- Python 3.12.
- Visual Studio Code hoặc Jupyter Notebook.
- Các thư viện được khai báo trong `requirements.txt`.

### 6.2. Chuẩn bị dữ liệu

Tải bộ dữ liệu Olist từ Kaggle, giải nén và đặt đầy đủ 9 file CSV gốc vào thư mục `data/raw/`.

### 6.3. Tạo môi trường ảo

Mở Terminal tại thư mục gốc của dự án.

```powershell
python -m venv .venv3.12
```

Đảm bảo lệnh trên sử dụng Python 3.12. Nếu đã có môi trường ảo phù hợp thì không cần tạo lại.

Kích hoạt môi trường ảo trên Windows:

```powershell
.\.venv3.12\Scripts\Activate.ps1
```

Cài đặt các thư viện cần thiết:

```powershell
python -m pip install -r requirements.txt
```

### 6.4. Chạy quy trình xử lý dữ liệu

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

Nếu một bước phát sinh lỗi, cần xử lý lỗi trước khi chạy bước tiếp theo.

Các script sẽ tự động tạo hoặc cập nhật những file dữ liệu và báo cáo tương ứng. Không cần chỉnh sửa thủ công các file CSV đầu ra.

Lưu ý: Chạy lại script có thể ghi đè các file đầu ra hiện có.

### 6.5. Chạy phân tích EDA

Sau khi chạy thành công các script:

1. Mở `notebooks/06_eda.ipynb`.
2. Chọn Kernel thuộc môi trường Python đã cài đặt.
3. Đảm bảo thư mục làm việc của notebook là `notebooks/`.
4. Chọn Restart Kernel và Run All.
5. Lưu notebook.

Các báo cáo và biểu đồ EDA sẽ được tự động tạo lại.

## 7. Kết quả xử lý dữ liệu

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

| Tập dữ liệu | Số đơn hàng | Tỷ lệ thực tế |
|---|---:|---:|
| Train | 63.476 | 70,55% |
| Validation | 12.237 | 13,60% |
| Test | 14.265 | 15,85% |
| **Tổng cộng** | **89.978** | **100%** |

Tỷ lệ thực tế khác nhẹ so với tỷ lệ mục tiêu ban đầu do quá trình kiểm soát thời điểm khả dụng của nhãn.

Không có đơn hàng trùng lặp giữa ba tập dữ liệu.

### 7.3. Phân phối biến mục tiêu trên tập Train

| Trạng thái | Số đơn hàng | Tỷ lệ |
|---|---:|---:|
| Giao đúng hạn hoặc sớm | 59.243 | 93,33% |
| Giao trễ | 4.233 | 6,67% |

Kết quả cho thấy dữ liệu bị mất cân bằng lớp. Số đơn hàng giao trễ thấp hơn đáng kể so với số đơn hàng giao đúng hạn.

Đây là vấn đề cần được lưu ý trong quá trình huấn luyện và đánh giá mô hình.

### 7.4. Kết quả kiểm tra và kiểm thử

| Nội dung | Kết quả |
|---|---|
| Kiểm tra Data Leakage đạt yêu cầu | 33 |
| Kiểm tra Data Leakage thất bại | 0 |
| Giả định về khả dụng của đặc trưng | 5 |
| Bài kiểm thử tự động thành công | 10/10 |

Các bài kiểm thử xác nhận cấu trúc dữ liệu, biến mục tiêu, ID, sự nhất quán giữa các tập, tính hợp lệ của đặc trưng và Data Dictionary.

## 8. Hướng dẫn sử dụng dữ liệu để huấn luyện mô hình

Thành viên thực hiện Machine Learning sử dụng các file trong `data/processed/`.

| File | Mục đích sử dụng |
|---|---|
| `train.csv` | Huấn luyện mô hình |
| `validation.csv` | So sánh mô hình và lựa chọn tham số |
| `test.csv` | Đánh giá mô hình cuối cùng |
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

Ví dụ đọc tập Train:

```python
import pandas as pd

df_train = pd.read_csv("data/processed/train.csv")

TARGET = "late_delivery"

excluded_columns = [
    "order_id",
    "customer_id",
    "late_delivery",
    "split"
]

X_train = df_train.drop(columns=excluded_columns)
y_train = df_train[TARGET]

print(X_train.shape)
print(y_train.shape)
```

Đoạn code trên được chạy từ thư mục gốc của dự án.

Thực hiện tương tự với tập Validation và Test.

### 8.3. Những nguyên tắc cần tuân thủ

- Không chia lại dữ liệu một cách ngẫu nhiên.
- Không đưa ID, Target và Split vào đặc trưng đầu vào.
- Chỉ học các tham số tiền xử lý từ tập Train.
- Sử dụng các tham số đã học từ Train để biến đổi Validation và Test.
- Chỉ sử dụng Validation để lựa chọn mô hình và tối ưu tham số.
- Giữ Test cho bước đánh giá cuối cùng.
- Không chỉ dựa vào Accuracy để đánh giá mô hình vì dữ liệu bị mất cân bằng lớp.

Dữ liệu bàn giao vẫn chứa một số giá trị thiếu hợp lệ. Việc điền giá trị thiếu, chuẩn hóa thang đo và mã hóa biến phân loại sẽ được thực hiện trong giai đoạn Preprocessing.

## 9. Giới hạn và giả định của dữ liệu

Bộ dữ liệu Olist không cung cấp đầy đủ thông tin lịch sử để xác minh chính xác thời điểm khả dụng của tất cả các đặc trưng.

Vì vậy, dự án sử dụng các giả định sau:

1. Thông tin các mục hàng, giá và phí vận chuyển đã có tại thời điểm xác nhận đơn hàng.
2. Khối lượng và kích thước sản phẩm đã được biết tại thời điểm dự đoán.
3. Thông tin địa lý được xem là dữ liệu tham chiếu tương đối cố định.
4. Thông tin thanh toán đã có tại thời điểm xác nhận đơn hàng.
5. Ngày giao hàng dự kiến đã có tại thời điểm xác nhận và không bị sửa đổi bằng thông tin tương lai.

Các giả định này được ghi nhận trong báo cáo Data Leakage và chưa thể xác minh hoàn toàn bằng dữ liệu hiện có.

Do đó, kết quả kiểm tra không phát hiện Data Leakage trong các điều kiện đã kiểm tra, nhưng không đồng nghĩa với việc có thể loại trừ tuyệt đối mọi khả năng rò rỉ dữ liệu.

Ngoài ra, bộ dữ liệu được xây dựng từ những đơn hàng đã giao thành công. Mô hình không trực tiếp giải quyết bài toán dự đoán đơn hàng bị hủy hoặc không được giao.

## 10. Phân công công việc

| Thành viên | Trách nhiệm chính |
|---|---|
| Thành viên 1 | Xử lý dữ liệu, xây dựng đặc trưng, EDA, kiểm tra Data Leakage, kiểm thử và bàn giao dữ liệu |
| Thành viên 2 | Preprocessing, xây dựng Pipeline, huấn luyện và so sánh các mô hình |
| Thành viên 3 | Tối ưu tham số, đánh giá mô hình, giải thích kết quả, dự đoán và xây dựng Dashboard Power BI |

Báo cáo tổng hợp của nhóm được thực hiện sau khi hoàn thành toàn bộ các giai đoạn.

## 11. Tiến độ dự án

### Giai đoạn 1: Data Engineering & EDA — Hoàn thành

- [x] Tìm hiểu dữ liệu.
- [x] Kiểm tra chất lượng dữ liệu.
- [x] Tạo biến mục tiêu.
- [x] Chia tập theo thời gian.
- [x] Làm sạch dữ liệu.
- [x] Xây dựng đặc trưng.
- [x] Tổng hợp Dataset.
- [x] Kiểm tra Data Leakage.
- [x] Xây dựng Data Dictionary.
- [x] Phân tích khám phá dữ liệu.
- [x] Hoàn thiện mã nguồn Python.
- [x] Kiểm thử dữ liệu.

### Giai đoạn 2: Preprocessing & Model Training

- [ ] Tiền xử lý dữ liệu.
- [ ] Xây dựng Pipeline.
- [ ] Xây dựng mô hình cơ sở.
- [ ] Huấn luyện và so sánh các mô hình.

### Giai đoạn 3: Model Optimization & Evaluation

- [ ] Tối ưu tham số.
- [ ] Đánh giá mô hình cuối cùng.
- [ ] Phân tích và giải thích kết quả.
- [ ] Xây dựng chức năng dự đoán.
- [ ] Xây dựng Dashboard Power BI.

### Giai đoạn 4: Báo cáo tổng hợp

- [ ] Tổng hợp kết quả của các thành viên.
- [ ] Hoàn thiện báo cáo Word.

## 12. Tổng kết

Giai đoạn chuẩn bị dữ liệu đã xây dựng thành công bộ dữ liệu gồm 89.978 đơn hàng và 20 đặc trưng phục vụ bài toán dự đoán giao hàng trễ.

Dữ liệu đã được làm sạch, chia tập theo thời gian, kiểm tra các nguy cơ Data Leakage và vượt qua 10 bài kiểm thử tự động.

Bộ dữ liệu hiện đã sẵn sàng để bàn giao cho giai đoạn tiền xử lý và xây dựng mô hình Machine Learning, với các giới hạn và giả định đã được ghi nhận.

---

## 13. Giai đoạn 2 – Tiền xử lý và huấn luyện mô hình

**Thành viên 2 · Ngô Hoàng Long · MSSV 2451062023 · Nhóm 5**

Giai đoạn này bao gồm kiểm tra dữ liệu, tiền xử lý, xây dựng Pipeline và so sánh mô hình. Kết quả dưới đây dùng để chọn ứng viên cho thành viên 3. Nhóm sẽ đánh giá trên Test sau khi chốt ngưỡng dự đoán.

Từ 20 đặc trưng do thành viên 1 bàn giao, nhóm so sánh sáu cấu hình để xác định những đơn hàng cần ưu tiên theo dõi ngay khi xác nhận đơn. **Logistic Regression** đạt Average Precision (AP) cao nhất trên Validation với **0,1207**. Mô hình phát hiện **372 trong 535 đơn trễ**, đồng thời tạo **3.684 cảnh báo sai**.

[Báo cáo Markdown](bao_cao_thanh_vien_2.md) · [Báo cáo Word](reports/report_tv2.docx) · [Mã huấn luyện](scripts/train.py) · [So sánh trên Validation](reports/metrics/model_comparison.csv)

### 13.1. Dữ liệu đầu vào

Mỗi dòng đại diện cho một đơn hàng đã giao thành công. Nhãn `late_delivery` bằng 1 nếu đơn giao trễ và bằng 0 nếu giao đúng hạn hoặc sớm hơn dự kiến.

| Tập dữ liệu | Số đơn | Vai trò |
| --- | ---: | --- |
| Train | 63.476 | Huấn luyện và kiểm định theo thời gian |
| Validation | 12.237 | So sánh các mô hình trên cùng một giai đoạn |
| Test | 14.265 | Dành cho đánh giá cuối cùng của thành viên 3 |

Tập Train có 4.233 đơn trễ (6,67%). Trên Validation, tỷ lệ này giảm còn 4,37%. Vì vậy, mô hình luôn dự đoán đúng hạn vẫn đạt Accuracy 95,63% dù bỏ sót toàn bộ 535 đơn trễ. Nhóm ưu tiên **AP** để đánh giá khả năng xếp các đơn trễ lên đầu danh sách khi xét nhiều ngưỡng cảnh báo.

### 13.2. Quy trình huấn luyện

1. **Kiểm tra dữ liệu.** Kiểm tra cấu trúc 24 cột, nhãn nhị phân và mã đơn trùng giữa hai tập. Loại `order_id`, `customer_id`, `late_delivery` và `split` khỏi đầu vào mô hình.
2. **Tiền xử lý.** Với 19 biến số, điền giá trị thiếu bằng trung vị rồi chuẩn hóa bằng `StandardScaler`. Với `customer_state`, điền giá trị phổ biến nhất rồi mã hóa one-hot. Pipeline tạo 46 cột khi học trên toàn bộ Train.
3. **Xử lý mất cân bằng.** Logistic Regression và ba mô hình cây dùng `class_weight="balanced"`. KNN dùng 5 láng giềng có trọng số bằng nhau. Dummy dự đoán lớp phổ biến nhất để làm mốc so sánh.
4. **Kiểm định theo thời gian.** Chia Train thành ba lượt kiểm định với cửa sổ huấn luyện mở rộng. Mỗi lượt chỉ học từ các đơn đã giao trước khi kỳ kiểm định bắt đầu. Ngày giao thực tế chỉ dùng để kiểm tra điều kiện này. Mỗi lượt học lại toàn bộ quy trình tiền xử lý trên phần huấn luyện của lượt đó.
5. **Đánh giá trên Validation.** Huấn luyện lại từng cấu hình trên toàn bộ Train rồi dự đoán trên Validation. Tập Test chưa được sử dụng ở giai đoạn này.

### 13.3. Kết quả so sánh

Cột AP trung bình tổng hợp ba lượt kiểm định trên Train. Các cột còn lại đo trên Validation. Precision, Recall và F1 tính cho lớp giao trễ theo quyết định mặc định của từng mô hình.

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

Logistic Regression đạt AP cao nhất ở cả ba lượt kiểm định, lần lượt là 0,0816, 0,1313 và 0,1955. Mô hình cũng dẫn đầu trên Validation. So với HistGradientBoosting, mô hình phát hiện thêm 22 đơn trễ nhưng tạo thêm 297 cảnh báo sai. HistGradientBoosting đạt F1 cao hơn một chút ở ngưỡng mặc định (0,1639 so với 0,1621).

Với Logistic Regression, chỉ 372 trong 4.056 cảnh báo là đơn trễ thực sự (Precision 9,17%). Trong 535 đơn trễ thực tế, mô hình còn bỏ sót 163 đơn. Hai con số này cho thấy cần cân nhắc cả số cảnh báo sai và số đơn trễ bị bỏ sót khi chọn ngưỡng.

[Xem ma trận nhầm lẫn, đường ROC và Precision–Recall của Logistic Regression](reports/modeling/Logistic_Regression.png)

### 13.4. Mã nguồn và cách chạy

| File | Chức năng |
| --- | --- |
| [config.py](scripts/config.py) | Khai báo đường dẫn, 20 đặc trưng, nhãn, số kỳ kiểm định và hạt giống ngẫu nhiên. |
| [preprocessing.py](scripts/preprocessing.py) | Kiểm tra dữ liệu, tạo Pipeline mới, thống kê lớp và xác định các kỳ kiểm định. |
| [baseline.py](scripts/baseline.py) | Đánh giá DummyClassifier với chiến lược chọn lớp phổ biến nhất. |
| [train.py](scripts/train.py) | Khởi tạo mô hình, huấn luyện và xuất bảng kết quả cùng biểu đồ. |
| [model_comparison.py](scripts/model_comparison.py) | Tính chỉ số, đối chiếu với ma trận nhầm lẫn và tổng hợp kết quả. |

Chạy các lệnh từ thư mục gốc trong môi trường Python 3.12 đã cài [các thư viện của nhóm](requirements.txt). Cần hai tệp `data/processed/train.csv`, `data/processed/validation.csv` và tệp thời gian `data/raw/olist_orders_dataset.csv`.

**Kiểm tra bản bàn giao.** Lệnh sau chạy [các kiểm thử của thành viên 2](tests/test_tv2.py), bao gồm việc tính lại mô hình cơ sở. Các kiểm thử ghi tệp tạm riêng và giữ nguyên kết quả đã lưu.

```bash
python -m unittest discover -s tests -p "test_tv2.py" -v
```

**Cập nhật sáu bảng sau khi chạy notebook 12.** Lệnh sau đọc ba bảng trong `reports/modeling/`, đối chiếu với dữ liệu đầu vào rồi xuất lại `reports/metrics/`. Lệnh này không huấn luyện lại mô hình.

```bash
python scripts/model_comparison.py
```

**Huấn luyện lại để đối chiếu.** Lệnh sau ghi vào thư mục riêng, giữ nguyên các số liệu trong báo cáo.

```bash
python scripts/train.py --reports-dir reports/kiem_tra_tv2
```

Khi bỏ tùy chọn `--reports-dir`, lệnh huấn luyện sẽ cập nhật cả `reports/modeling/` và `reports/metrics/`. Lệnh cũ `python scripts/tv2_modeling.py` gọi cùng quy trình. Các số liệu đã công bố sử dụng Python 3.12.7, pandas 3.1.2 và scikit-learn 1.9.1. Khi thay đổi môi trường, cần đối chiếu kết quả trước khi thay số trong báo cáo.

| Notebook | Nội dung |
| --- | --- |
| [07 · Tiền xử lý](notebooks/07_preprocessing.ipynb) | Kiểm tra dữ liệu thiếu, tỷ lệ lớp và đầu ra của pipeline |
| [08 · Baseline](notebooks/08_baseline.ipynb) | Thiết lập mốc so sánh bằng DummyClassifier |
| [09 · Logistic Regression](notebooks/09_logistic_regression.ipynb) | Huấn luyện hồi quy logistic với trọng số cân bằng |
| [10 · KNN](notebooks/10_knn.ipynb) | Phân loại theo đa số trong 5 láng giềng gần nhất |
| [11 · Mô hình cây](notebooks/11_tree_models.ipynb) | Đánh giá Decision Tree, Random Forest và HistGradientBoosting |
| [12 · So sánh mô hình](notebooks/12_model_comparison.ipynb) | Kiểm định theo thời gian, so sánh sáu cấu hình và xuất kết quả |

### 13.5. Bảng kết quả và biểu đồ

| File trong `reports/metrics/` | Cách đọc |
| --- | --- |
| [input_checks.csv](reports/metrics/input_checks.csv) | Mỗi dòng là một điều kiện đã kiểm tra (`PASS`) hoặc thống kê mô tả (`INFO`). Nếu có vi phạm, chương trình dừng và nêu điều kiện cụ thể. |
| [class_balance.csv](reports/metrics/class_balance.csv) | Số đơn và tỷ lệ của từng lớp trên Train và Validation. Trọng số huấn luyện chỉ tính trên Train. |
| [baseline_metrics.csv](reports/metrics/baseline_metrics.csv) | Một dòng Dummy với chỉ số Validation và thống kê AP qua ba kỳ. |
| [model_comparison.csv](reports/metrics/model_comparison.csv) | Sáu cấu hình trên Validation. `AP_cv_mean` và `AP_cv_std` là trung bình và độ lệch chuẩn AP qua ba kỳ trên Train. |
| [folds.csv](reports/metrics/folds.csv) | Thời gian từng kỳ, số đơn huấn luyện, số đơn kiểm định và số đơn chưa có nhãn lúc bắt đầu kỳ. |
| [temporal_cv.csv](reports/metrics/temporal_cv.csv) | Mỗi dòng ứng với một mô hình và một kỳ, tổng cộng 18 dòng. |

Thư mục [modeling](reports/modeling/) giữ các biểu đồ và ba bảng gốc của notebook 12. Bảng `model_comparison.csv` giữ nguyên số liệu từ `validation_comparison.csv`. Hai tệp kiểm định theo thời gian được giữ nguyên tên và nội dung ở cả hai thư mục.

### 13.6. Bàn giao cho thành viên 3

Cấu hình đề xuất là `LogisticRegression(class_weight="balanced", max_iter=1000)` kết hợp với Pipeline ở mục 13.2. Điểm dự đoán dùng để xếp hạng rủi ro và chưa được hiệu chỉnh thành xác suất giao trễ.

Thành viên 3 có thể tiếp tục tối ưu siêu tham số trên Train bằng các kỳ kiểm định theo thời gian, sau đó chọn ngưỡng trên Validation theo số đơn có thể kiểm tra mỗi ngày. Sau khi cố định cấu hình và ngưỡng, nhóm sẽ đánh giá trên Test, phân tích các trường hợp dự đoán sai và tổng hợp kết quả cho Dashboard Power BI.
