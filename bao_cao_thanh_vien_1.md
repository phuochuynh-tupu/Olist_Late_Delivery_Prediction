# BÁO CÁO THÀNH VIÊN 1

## 1. Thông tin sinh viên

| Thông tin | Nội dung |
|---|---|
| Họ và tên | Huỳnh Hữu Phước (Nhóm trưởng) |
| Mã số sinh viên | 2451060004 |
| Nhóm | 5 |
| Môn | Máy học |
| Đề tài | Dự đoán khả năng giao hàng trễ của đơn hàng thương mại điện tử sử dụng dữ liệu Olist và Machine Learning |

## 2. Bảng phân công nhiệm vụ của nhóm

| Thành viên | Công việc được phân công | Tỷ lệ công việc |
|---|---|---:|
| Thành viên 1 (Nhóm trưởng) | Tìm hiểu, kiểm tra và làm sạch dữ liệu; tạo biến mục tiêu, chia tập theo thời gian; xây dựng đặc trưng, tổng hợp bộ dữ liệu, kiểm tra Data Leakage; tạo Data Dictionary, EDA, hoàn thiện mã nguồn và kiểm thử; tổng hợp báo cáo Word của nhóm. | ≈ 33,33% |
| Thành viên 2 | Kiểm tra dữ liệu đầu vào; xử lý dữ liệu thiếu, mã hóa, chuẩn hóa và mất cân bằng lớp; xây dựng Pipeline và mô hình cơ sở; huấn luyện Logistic Regression, Decision Tree, Random Forest và Boosting; kiểm định theo thời gian, so sánh và chọn ứng viên; thiết kế slide thuyết trình. | ≈ 33,33% |
| Thành viên 3 | Kiểm tra Pipeline; tối ưu siêu tham số và ngưỡng dự đoán; phân tích Overfitting/Underfitting; đánh giá cuối cùng trên Test; giải thích mô hình, phân tích lỗi, lưu mô hình, xây dựng và kiểm thử chức năng dự đoán; hoàn thiện README, requirements, kiểm tra khả năng tái lập và xây dựng Dashboard Power BI. | ≈ 33,33% |
| **Tổng cộng** | **33 nhiệm vụ, chia đều 11 nhiệm vụ cho mỗi thành viên.** | **100%** |

*Tỷ lệ trên được tính theo số nhiệm vụ trong bảng phân công (11/33 cho mỗi thành viên), không phải trọng số độ khó hay thời gian thực tế. Các tỷ lệ được làm tròn.*

## 3. Công việc thành viên 1 đã hoàn thành

| STT | Công việc | Kết quả thực hiện |
|---:|---|---|
| 1 | Tìm hiểu dữ liệu | Đọc và tìm hiểu cấu trúc, ý nghĩa và mối quan hệ của 9 bảng dữ liệu Olist. |
| 2 | Kiểm tra chất lượng dữ liệu | Kiểm tra dữ liệu thiếu, trùng lặp, kiểu dữ liệu, ngoại lệ và lỗi nghiệp vụ; xuất báo cáo CSV. |
| 3 | Tạo biến mục tiêu và chia tập | Tạo `late_delivery` (0: giao đúng hạn hoặc sớm; 1: giao trễ). Chọn thời điểm dự đoán là `order_approved_at`. Chia Train, Validation và Test theo thời gian, có kiểm soát thời điểm khả dụng của nhãn. |
| 4 | Làm sạch dữ liệu | Loại bỏ dữ liệu trùng lặp, xử lý giá trị không hợp lệ, chuẩn hóa mã ZIP và làm sạch tọa độ địa lý; không học thống kê từ Test. |
| 5 | Xây dựng đặc trưng | Tạo 20 đặc trưng: 5 về thời gian, 7 về sản phẩm, 4 về địa lý và 4 về thanh toán. |
| 6 | Tổng hợp bộ dữ liệu | Kết hợp các bảng theo `order_id`, tạo bộ dữ liệu cấp đơn hàng gồm 89.978 đơn hàng và 24 cột, không trùng ID giữa ba tập. |
| 7 | Kiểm tra Data Leakage | Thực hiện 38 mục kiểm tra và ghi nhận: 33 PASS, 0 FAIL, 5 giả định về khả dụng của thông tin chưa thể xác minh hoàn toàn. |
| 8 | Xuất dữ liệu và Data Dictionary | Xuất Train, Validation, Test, bộ dữ liệu tổng hợp và từ điển mô tả đủ 24 cột. |
| 9 | Phân tích khám phá dữ liệu (EDA) | Phân tích trên tập Train, gồm phân phối nhãn, thống kê mô tả, dữ liệu thiếu và tương quan; xuất 10 báo cáo CSV và 8 biểu đồ. |
| 10 | Hoàn thiện mã nguồn và kiểm thử | Hoàn thiện 6 notebook, 8 script xử lý và 1 file kiểm thử. Chạy lại quy trình xử lý; cả 10 bài kiểm thử tự động đều đạt. Chuẩn bị README và môi trường để thành viên tiếp theo có thể sử dụng. |

**Trạng thái:** Hoàn thành 100% công việc được giao cho thành viên 1.

### Kết quả bộ dữ liệu bàn giao

| Tập dữ liệu | Số đơn hàng | Tỷ lệ |
|---|---:|---:|
| Train | 63.476 | 70,55% |
| Validation | 12.237 | 13,60% |
| Test | 14.265 | 15,85% |
| **Tổng cộng** | **89.978** | **100%** |

Bộ dữ liệu có 20 đặc trưng đầu vào. Tỷ lệ giao hàng trễ trên tập Train là 6,67%, cho thấy dữ liệu có hiện tượng mất cân bằng lớp. Các giá trị thiếu hợp lệ được giữ lại để thành viên 2 xử lý trong giai đoạn Preprocessing.

## 4. Xác nhận bàn giao cho thành viên 2

Thành viên 1 xác nhận đã hoàn thành phần công việc lập trình, xử lý và phân tích dữ liệu, đồng thời bàn giao các sản phẩm cần thiết cho thành viên 2 tiếp tục tiền xử lý và huấn luyện mô hình.

**Sản phẩm bàn giao:**

- `data/processed/`: `train.csv`, `validation.csv`, `test.csv`, `ml_dataset.csv` và `data_dictionary.csv`.
- `data/interim/`: Dữ liệu đã làm sạch và các bảng đặc trưng trung gian.
- `notebooks/`, `scripts/` và `tests/`: Notebook, mã nguồn xử lý và kiểm thử tự động.
- `reports/`: Báo cáo chất lượng, báo cáo Data Leakage, kết quả EDA và biểu đồ.
- `README.md`, `requirements.txt`: Hướng dẫn sử dụng và thiết lập môi trường dự án.

**Lưu ý khi tiếp nhận:** Giữ nguyên cách chia tập theo thời gian, chỉ học các tham số tiền xử lý trên dữ liệu huấn luyện, giữ Test cho đánh giá cuối cùng và không đưa ID, Target hoặc Split vào đầu vào mô hình. Năm giả định về khả dụng của đặc trưng được ghi trong `reports/data_quality/leakage_checks.csv`; không xem kết quả kiểm tra là bằng chứng loại trừ tuyệt đối mọi Data Leakage.

| Thông tin bàn giao | Nội dung |
|---|---|
| Người bàn giao | Huỳnh Hữu Phước – Thành viên 1 (Nhóm trưởng) |
| Người tiếp nhận | Thành viên 2 |
| Ngày hoàn thành | 07/12/2026 |
| Ngày bàn giao | 08/12/2026 |


