# Hướng dẫn dựng Dashboard Power BI 2 trang — Olist Late Delivery Prediction

**Nhiệm vụ 11 · Thành viên 3 · Nhóm 5**

> **Lưu ý kỹ thuật:** Tệp `dashboard/late_delivery_dashboard.pbix` chứa cơ sở dữ liệu nhị phân `VertiPaq` độc quyền nên phải được tạo và lưu trực tiếp bằng **Microsoft Power BI Desktop**. Bộ tài nguyên đi kèm trong thư mục này ([powerbi_theme.json](powerbi_theme.json), [power_query_m.pq](power_query_m.pq), [dax_measures.dax](dax_measures.dax)) cho phép dựng xong Dashboard hoàn chỉnh trong khoảng **10 phút**, đọc thẳng **9 tệp CSV đã có** mà không tạo bất kỳ CSV trung gian nào.

---

## 1. Kiến trúc 2 trang & 9 nguồn CSV trực tiếp

| Trang | Query trong Power BI | Nguồn CSV gốc (đọc trực tiếp) | Kích thước | Vai trò |
| --- | --- | --- | --- | --- |
| Trang 1 | `train` | [train.csv](../data/processed/train.csv) | `63.476 × 24` | KPI động, slicer, phân bố lớp, tuyến, hạn giao, thứ trong tuần |
| Trang 1 | `state_summary` | [state_summary.csv](../reports/eda/state_summary.csv) | `27 × 4` | Tổng hợp nhanh tỷ lệ trễ theo bang (tham chiếu EDA TV1) |
| Trang 1 | `target_comparison` | [target_comparison.csv](../reports/eda/target_comparison.csv) | `19 × 4` | So sánh trung vị 19 biến số giữa đúng hạn & giao trễ |
| Trang 2 | `model_comparison` | [model_comparison.csv](../reports/metrics/model_comparison.csv) | `6 × 13` | So sánh 6 mô hình (`AP`, `AP_cv_mean`) của TV2 trên Validation |
| Trang 2 | `final_metrics` | [final_metrics.csv](../reports/metrics/final_metrics.csv) | `4 × 22` | KPI cuối cùng trên Train, Validation, Test và Dummy Test |
| Trang 2 | `confusion_matrix` | [confusion_matrix.csv](../reports/metrics/confusion_matrix.csv) | `4 × 11` | Ma trận nhầm lẫn chi tiết trên Test (`TN`, `FP`, `FN`, `TP`) |
| Trang 2 | `feature_importance` | [feature_importance.csv](../reports/metrics/feature_importance.csv) | `46 × 14` | Trọng số chuẩn hóa, Odds Ratio và Permutation Importance |
| Trang 2 | `error_analysis` | [error_analysis.csv](../reports/metrics/error_analysis.csv) | `42 × 20` | Phân tích lỗi đa chiều & dịch chuyển phân phối theo thời gian |
| Trang 2 | `predictions` | [predictions.csv](../reports/metrics/predictions.csv) | `14.265 × 10` | Xếp hạng rủi ro từng đơn hàng trên Test (`risk_rank`) |

---

## 2. Bước A — Nạp Theme & 9 tệp CSV qua Power Query

1. Mở **Microsoft Power BI Desktop** → **File → Blank report**.
2. Nạp giao diện chuẩn: **View → Themes → Browse for themes** → chọn [powerbi_theme.json](powerbi_theme.json).
3. Mở **Home → Transform data** để vào Power Query Editor:
   - Chọn **Home → Manage Parameters → New Parameter**:
     - `Name`: `ProjectRoot`
     - `Type`: `Text`
     - `Current Value`: `d:\Code\Olist_Late_Delivery_Prediction_new` *(đổi nếu lưu dự án ở ổ đĩa/thư mục khác)*.
   - Lần lượt tạo **9 Blank Query** (**Home → New Source → Blank Query → Advanced Editor**), đặt đúng tên query (`train`, `state_summary`, `target_comparison`, `model_comparison`, `final_metrics`, `confusion_matrix`, `feature_importance`, `error_analysis`, `predictions`) và dán đoạn mã M tương ứng từ [power_query_m.pq](power_query_m.pq).
   - Xác nhận nhanh 3 điểm lưu ý trước khi nạp:
     - Mọi lệnh `Csv.Document` giữ nguyên `Encoding = 65001` và `QuoteStyle = QuoteStyle.Csv` (tránh vỡ dấu phẩy tiếng Việt trong `error_analysis` & `feature_importance`).
     - Mọi lệnh `Table.TransformColumnTypes` giữ nguyên văn hóa `"en-US"` (tránh lỗi dấu thập phân `,`/`.` trên Windows tiếng Việt).
     - `target_comparison` tự đổi `Column1` → `feature`; `final_metrics[is_final_test]` và `confusion_matrix[is_correct]` là `type logical`; `predictions[is_correct]` là `Int64.Type`.
4. Nhấn **Home → Close & Apply**.

---

## 3. Bước B — Model View, Sort by Column & DAX Measures

1. **Thiết lập duy nhất 1 quan hệ (Model View):**
   - Kéo `confusion_matrix[outcome]` (`1`) → `predictions[outcome]` (`*`), **Cross filter direction: Single**.
   - Ý nghĩa: khi bấm vào bất kỳ ô `TP`/`FP`/`FN`/`TN` nào trên Ma trận nhầm lẫn Trang 2, bảng Top đơn rủi ro cao sẽ tự lọc theo đúng loại lỗi đó.
   - *Không* nối `state_summary` với `train` để tránh mơ hồ lọc chéo; mọi KPI & biểu đồ động Trang 1 đều tính trực tiếp từ bảng `train`.
2. **Đặt Sort by Column (Table View):**
   - Chọn cột `train[promised_days_group]` → **Column tools → Sort by column** → `promised_days_order`.
   - Chọn cột `train[weekday_name]` → **Column tools → Sort by column** → `approval_dayofweek`.
3. **Tạo bảng chứa Measures:**
   - Chọn **Home → Enter Data**, đặt tên bảng là `_Measures`, nhấn **Load**.
   - Lần lượt chọn **Modeling → New measure** và dán toàn bộ công thức từ [dax_measures.dax](dax_measures.dax), gán định dạng hiển thị theo chú thích trong tệp.

---

## 4. Bước C — Thiết kế Trang 1: `1. Tổng quan Train` (16:9 · `1280×720`)

Đổi tên trang 1 thành `1. Tổng quan Train` (Canvas settings → `16:9`). Bố cục khuyến nghị:

```text
+-----------------------------------------------------------------------------+
| [Tiêu đề] TỔNG QUAN TẬP TRAIN (63.476 đơn · Tỷ lệ trễ 6,67%)                |
+-----------+-----------+-----------+-----------+-----------+-----------------+
| Card 1    | Card 2    | Card 3    | Card 4    | Card 5    | 3 Slicers:      |
| Tổng đơn  | Đơn trễ   | Tỷ lệ trễ | Hạn giao  | Cước TB   | Bang · Tuyến    |
| 63,476    | 4,233     | 6.67%     | TB 24.69  | 21.94     | Cuối tuần       |
+-----------+-----------+-----------+-----------+-----------+-----------------+
| Donut Chart                 | Clustered Bar Chart (Top 15 Bang)             |
| Tỷ lệ đúng hạn vs giao trễ  | Tỷ lệ trễ (%) & Tổng đơn theo customer_state  |
+-----------------------------+-----------------------------------------------+
| Clustered Column Chart      | Clustered Column     | Table                  |
| Tỷ lệ trễ theo nhóm hạn     | Tỷ lệ trễ theo thứ   | So sánh trung vị       |
| giao (promised_days_group)  | (weekday_name)       | (target_comparison)    |
+-----------------------------+----------------------+------------------------+
```

| Vị trí | Loại Visual | Nguồn / Cột / Measure | Thiết lập chính |
| --- | --- | --- | --- |
| Hàng trên | 5 × Card | `[Train Total Orders]`, `[Train Late Orders]`, `[Train Late Rate]`, `[Train Avg Promised Days]`, `[Train Avg Freight BRL]` | Hiển thị `None` cho *Display units*, bật viền `#E2E8F0` |
| Góc phải trên | 3 × Slicer (Dropdown/Tile) | `train[customer_state]`, `train[route_type]`, `train[is_weekend]` | Cho phép chọn nhiều mục, bật *Select all* |
| Giữa trái | Donut chart | Legend: `train[delivery_status]` · Values: `[Train Total Orders]` | Màu: Đúng hạn `#1E9E7A`, Giao trễ `#D94848` |
| Giữa phải | Line and stacked column / Clustered bar | Y-axis: `train[customer_state]` · X-axis: `[Train Late Rate]` · Tooltips: `[Train Total Orders]`, `[Train Late Orders]` | Bộ lọc Visual Top N = `15` bang theo `[Train Late Rate]` (hoặc dùng `state_summary` nếu muốn xem bảng tĩnh) |
| Dưới trái | Clustered column chart | X-axis: `train[promised_days_group]` · Y-axis: `[Train Late Rate]` · Tooltips: `[Train Total Orders]` | Sắp tăng dần theo `promised_days_order` (`<=10` → `>22 ngày`) |
| Dưới giữa | Clustered column chart | X-axis: `train[weekday_name]` · Y-axis: `[Train Late Rate]` | Sắp tăng dần theo `approval_dayofweek` (`T2` → `CN`) |
| Dưới phải | Table | `target_comparison[feature]`, `[on_time_median]`, `[late_median]`, `[difference]` | Làm tròn `2` chữ số thập phân, tô màu có điều kiện cột `difference` |

---

## 5. Bước D — Thiết kế Trang 2: `2. Kết quả mô hình` (16:9 · `1280×720`)

Thêm trang mới, đổi tên thành `2. Kết quả mô hình` (Canvas settings → `16:9`). Bố cục khuyến nghị:

```text
+-----------------------------------------------------------------------------+
| [Tiêu đề] KẾT QUẢ MÔ HÌNH CUỐI (Logistic Regression · Ngưỡng khóa 0,1153)   |
+-----------+-----------+-----------+-----------+-----------+-----------------+
| Test AP   | AP Lift   | ROC-AUC   | Precision | Recall    | Cảnh báo / Drift|
| 0.0812    | 1.88×     | 0.6687    | 6.89%     | 36.95%    | 3,308 | -22.49% |
+-----------+-----------+-----------+-----------+-----------+-----------------+
| Clustered Bar Chart         | Matrix               | Diverging Bar Chart    |
| So sánh 6 mô hình TV2       | Confusion Matrix     | Top 10 Feature         |
| (AP & AP_cv_mean)           | trên Test (14.265)   | Importance (Coef)      |
+-----------------------------+----------------------+------------------------+
| Slicer: analysis_type (by_shipping_route / by_promised_days_bin / drift)    |
| Combo Chart: error_analysis | Table: Top 10 đơn rủi ro cao (predictions)    |
| (n_orders vs actual/alert%) | Lọc Visual: risk_rank <= 10                   |
+-----------------------------+-----------------------------------------------+
```

| Vị trí | Loại Visual | Nguồn / Cột / Measure | Thiết lập chính |
| --- | --- | --- | --- |
| Hàng trên | 6 × Card | `[Test AP]`, `[Test AP Lift vs Dummy]`, `[Test ROC-AUC]`, `[Test Precision]`, `[Test Recall]`, `[Promised Days Drift Pct]` | Bổ sung Card phụ hoặc Subtitle ghi `[Locked Threshold]` = `0.1153`, `[Test Alert Count]` = `3,308`, `[Test F1]` = `0.1162` |
| Giữa trái | Clustered bar chart | Y-axis: `model_comparison[model]` · X-axis: `model_comparison[AP]`, `model_comparison[AP_cv_mean]` | Sắp giảm dần theo `AP` (`Logistic Regression` đứng đầu) |
| Giữa giữa | Matrix | Rows: `confusion_matrix[actual_name]` · Columns: `confusion_matrix[predicted_name]` · Values: `confusion_matrix[count]`, `[CM Pct of Total]` | Tô nền *Conditional formatting* theo `is_correct` (Đúng xanh `#1E9E7A`, Sai đỏ `#D94848`). Bấm ô bất kỳ để lọc bảng `predictions` |
| Giữa phải | Clustered bar chart | Y-axis: `feature_importance[encoded_feature]` · X-axis: `feature_importance[coefficient]` · Legend: `feature_importance[direction]` | Bộ lọc Visual: `importance_rank <= 10`. Màu `+` đỏ `#D94848`, `-` xanh `#1E9E7A` |
| Dưới trái | Slicer + Line & clustered column | Slicer: `error_analysis[analysis_type]` (chọn mặc định `by_shipping_route`) · X-axis: `error_analysis[segment]` · Column: `error_analysis[n_orders]` · Line: `[Error Segment Late Rate]`, `[Error Segment Alert Rate]` | Chuyển Slicer sang `temporal_drift_split` để minh họa `promised_days` giảm `-22.49%` từ Validation sang Test |
| Dưới phải | Table | `predictions[risk_rank]`, `[order_id]`, `[predicted_probability]`, `[predicted_label]`, `[outcome]`, `[error_type]` | Bộ lọc Visual: `risk_rank <= 10`, sắp tăng dần theo `risk_rank`; tự động đồng bộ khi click Ma trận nhầm lẫn |

> **Lưu ý thang phần trăm:** Các cột `*_pct`, `confusion_matrix[percent_of_total]` và `state_summary[late_rate]` trong CSV gốc đang lưu ở thang `0..100` (ví dụ `74.08`, `6.63`). Không bấm định dạng `%` trực tiếp lên các cột đó kẻo bị nhân 100 lần; hãy dùng các Measure đã chia 100 (`[CM Pct of Total]`, `[Error Segment Late Rate]`, `[Error Segment Alert Rate]`) hoặc định dạng kiểu số thập phân kèm nhãn `(%)`.

---

## 6. Bước E — Đối chiếu 12 số liệu bắt buộc & Lưu tệp `.pbix`

Trước khi lưu, kiểm tra khi **chưa bật Slicer** mọi Card/Bảng khớp chính xác 100%:

| # | Chỉ số / Ô kiểm tra | Giá trị bắt buộc | Đã kiểm tra |
| :---: | --- | ---: | :---: |
| 1 | `Train Total Orders` | `63,476` | [ ] |
| 2 | `Train Late Orders` / `Train On-Time Orders` | `4,233` / `59,243` | [ ] |
| 3 | `Train Late Rate` | `6.67%` | [ ] |
| 4 | `Train Avg Promised Days` / `Train Avg Distance km` | `24.69` / `607.23` | [ ] |
| 5 | `Test AP` vs `Test Dummy AP` (`Test AP Lift vs Dummy`) | `0.0812` vs `0.0433` (`1.88×`) | [ ] |
| 6 | `Test ROC-AUC` | `0.6687` | [ ] |
| 7 | `Test Precision` (`Test Precision Lift`) | `6.89%` (`1.59×`) | [ ] |
| 8 | `Test Recall` / `Test F1` / `Test F2` | `36.95%` / `0.1162` / `0.1974` | [ ] |
| 9 | `Locked Threshold` | `0.1153` | [ ] |
| 10 | `Test Alert Count` (`Test Alert Rate`) | `3,308` (`23.19%`) | [ ] |
| 11 | Confusion Matrix (`TN` / `FP` / `FN` / `TP`) | `10,568` / `3,080` / `389` / `228` | [ ] |
| 12 | `Promised Days Drift Pct` (Test vs Validation) | `-22.49%` | [ ] |

Sau khi khớp toàn bộ:
1. Vào **File → Save As**.
2. Lưu thành: `d:\Code\Olist_Late_Delivery_Prediction_new\dashboard\late_delivery_dashboard.pbix`.
3. Chụp ảnh màn hình 2 trang để Thành viên 2 đưa vào `presentation/final_presentation.pptx` và Thành viên 1 đưa vào `reports/final_report.docx`.
