// =============================================================================
// Olist Late Delivery Prediction — Power Query M Scripts (Nhóm 5 - TV3)
// Đọc TRỰC TIẾP 9 tệp CSV đã có trong dự án (không tạo CSV trung gian).
// Hướng dẫn: Trong Power BI Desktop -> Transform data -> tạo Parameter `ProjectRoot`
// và 9 Blank Query tương ứng (Home -> New Source -> Blank Query -> Advanced Editor).
// Bắt buộc giữ Encoding=65001, QuoteStyle=QuoteStyle.Csv và văn hóa "en-US".
// =============================================================================

// -----------------------------------------------------------------------------
// PARAMETER: ProjectRoot (Kiểu Text, đặt tên chính xác là ProjectRoot)
// Đổi giá trị nếu mở dự án ở thư mục khác trên máy cá nhân.
// -----------------------------------------------------------------------------
"d:\Code\Olist_Late_Delivery_Prediction_new" meta [
    IsParameterQuery = true,
    Type = "Text",
    IsParameterQueryRequired = true
]

// -----------------------------------------------------------------------------
// [TRANG 1 - 1/3] Query name: train
// Nguồn: data\processed\train.csv (63.476 dòng x 24 cột + 5 cột hiển thị)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\data\processed\train.csv"),
        [Delimiter = ",", Columns = 24, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"order_id", type text},
            {"customer_id", type text},
            {"approval_hours", type number},
            {"promised_days", Int64.Type},
            {"approval_dayofweek", Int64.Type},
            {"approval_hour", Int64.Type},
            {"is_weekend", Int64.Type},
            {"late_delivery", Int64.Type},
            {"total_items", Int64.Type},
            {"unique_products", Int64.Type},
            {"total_price", type number},
            {"total_freight", type number},
            {"total_weight_g", type number},
            {"total_volume_cm3", type number},
            {"total_sellers", Int64.Type},
            {"customer_state", type text},
            {"max_distance_km", type number},
            {"mean_distance_km", type number},
            {"same_state_ratio", type number},
            {"total_payment", type number},
            {"payment_count", type number},
            {"payment_type_count", type number},
            {"max_installments", type number},
            {"split", type text}
        },
        "en-US"
    ),
    AddedDeliveryStatus = Table.AddColumn(
        Typed,
        "delivery_status",
        each if [late_delivery] = 1 then "Giao trễ" else "Đúng hạn / sớm",
        type text
    ),
    AddedRouteType = Table.AddColumn(
        AddedDeliveryStatus,
        "route_type",
        each if [same_state_ratio] = 1 then "Nội bang" else "Liên bang",
        type text
    ),
    AddedPromisedGroup = Table.AddColumn(
        AddedRouteType,
        "promised_days_group",
        each
            if [promised_days] <= 10 then "<=10 ngày"
            else if [promised_days] <= 15 then "11-15 ngày"
            else if [promised_days] <= 22 then "16-22 ngày"
            else ">22 ngày",
        type text
    ),
    AddedPromisedOrder = Table.AddColumn(
        AddedPromisedGroup,
        "promised_days_order",
        each
            if [promised_days] <= 10 then 1
            else if [promised_days] <= 15 then 2
            else if [promised_days] <= 22 then 3
            else 4,
        Int64.Type
    ),
    AddedWeekdayName = Table.AddColumn(
        AddedPromisedOrder,
        "weekday_name",
        each
            if [approval_dayofweek] = 0 then "T2"
            else if [approval_dayofweek] = 1 then "T3"
            else if [approval_dayofweek] = 2 then "T4"
            else if [approval_dayofweek] = 3 then "T5"
            else if [approval_dayofweek] = 4 then "T6"
            else if [approval_dayofweek] = 5 then "T7"
            else "CN",
        type text
    )
in
    AddedWeekdayName

// -----------------------------------------------------------------------------
// [TRANG 1 - 2/3] Query name: state_summary
// Nguồn: reports\eda\state_summary.csv (27 dòng x 4 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\eda\state_summary.csv"),
        [Delimiter = ",", Columns = 4, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"customer_state", type text},
            {"total_orders", Int64.Type},
            {"late_orders", Int64.Type},
            {"late_rate", type number}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 1 - 3/3] Query name: target_comparison
// Nguồn: reports\eda\target_comparison.csv (19 dòng x 4 cột; tiêu đề cột 1 rỗng)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\eda\target_comparison.csv"),
        [Delimiter = ",", Columns = 4, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    RenamedFirstCol = Table.RenameColumns(PromotedHeaders, {{"Column1", "feature"}}),
    Typed = Table.TransformColumnTypes(
        RenamedFirstCol,
        {
            {"feature", type text},
            {"on_time_median", type number},
            {"late_median", type number},
            {"difference", type number}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 1/6] Query name: model_comparison
// Nguồn: reports\metrics\model_comparison.csv (6 dòng x 13 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\model_comparison.csv"),
        [Delimiter = ",", Columns = 13, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"model", type text},
            {"AP", type number},
            {"ROC_AUC", type number},
            {"Accuracy", type number},
            {"Precision", type number},
            {"Recall", type number},
            {"F1", type number},
            {"TN", Int64.Type},
            {"FP", Int64.Type},
            {"FN", Int64.Type},
            {"TP", Int64.Type},
            {"AP_cv_mean", type number},
            {"AP_cv_std", type number}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 2/6] Query name: final_metrics
// Nguồn: reports\metrics\final_metrics.csv (4 dòng x 22 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\final_metrics.csv"),
        [Delimiter = ",", Columns = 22, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"split", type text},
            {"model", type text},
            {"is_final_test", type logical},
            {"n_orders", Int64.Type},
            {"positive_count", Int64.Type},
            {"positive_rate", type number},
            {"threshold", type number},
            {"AP", type number},
            {"ROC_AUC", type number},
            {"Accuracy", type number},
            {"Precision", type number},
            {"Recall", type number},
            {"F1", type number},
            {"F2", type number},
            {"TN", Int64.Type},
            {"FP", Int64.Type},
            {"FN", Int64.Type},
            {"TP", Int64.Type},
            {"alert_count", Int64.Type},
            {"alert_rate", type number},
            {"ap_lift_vs_base", type number},
            {"precision_lift_vs_base", type number}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 3/6] Query name: confusion_matrix
// Nguồn: reports\metrics\confusion_matrix.csv (4 dòng x 11 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\confusion_matrix.csv"),
        [Delimiter = ",", Columns = 11, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"split", type text},
            {"actual_label", Int64.Type},
            {"actual_name", type text},
            {"predicted_label", Int64.Type},
            {"predicted_name", type text},
            {"outcome", type text},
            {"is_correct", type logical},
            {"count", Int64.Type},
            {"percent_of_total", type number},
            {"percent_of_actual", type number},
            {"percent_of_predicted", type number}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 4/6] Query name: feature_importance
// Nguồn: reports\metrics\feature_importance.csv (46 dòng x 14 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\feature_importance.csv"),
        [Delimiter = ",", Columns = 14, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"importance_rank", Int64.Type},
            {"encoded_feature", type text},
            {"source_feature", type text},
            {"feature_group", type text},
            {"coefficient", type number},
            {"abs_coefficient", type number},
            {"importance_share_pct", type number},
            {"odds_ratio", type number},
            {"direction", type text},
            {"source_perm_ap_drop_val", type number},
            {"source_perm_ap_std_val", type number},
            {"source_perm_ap_drop_test", type number},
            {"source_perm_ap_std_test", type number},
            {"description", type text}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 5/6] Query name: error_analysis
// Nguồn: reports\metrics\error_analysis.csv (42 dòng x 20 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\error_analysis.csv"),
        [Delimiter = ",", Columns = 20, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"analysis_type", type text},
            {"segment", type text},
            {"n_orders", Int64.Type},
            {"share_pct", type number},
            {"TP", Int64.Type},
            {"FP", Int64.Type},
            {"FN", Int64.Type},
            {"TN", Int64.Type},
            {"actual_late_rate_pct", type number},
            {"predicted_alert_rate_pct", type number},
            {"precision_pct", type number},
            {"recall_pct", type number},
            {"error_rate_pct", type number},
            {"mean_predicted_prob", type number},
            {"mean_promised_days", type number},
            {"median_promised_days", type number},
            {"mean_max_distance_km", type number},
            {"mean_same_state_ratio", type number},
            {"mean_total_freight", type number},
            {"insight", type text}
        },
        "en-US"
    )
in
    Typed

// -----------------------------------------------------------------------------
// [TRANG 2 - 6/6] Query name: predictions
// Nguồn: reports\metrics\predictions.csv (14.265 dòng x 10 cột)
// -----------------------------------------------------------------------------
let
    Source = Csv.Document(
        File.Contents(ProjectRoot & "\reports\metrics\predictions.csv"),
        [Delimiter = ",", Columns = 10, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"order_id", type text},
            {"customer_id", type text},
            {"late_delivery", Int64.Type},
            {"predicted_probability", type number},
            {"predicted_label", Int64.Type},
            {"threshold", type number},
            {"outcome", type text},
            {"is_correct", Int64.Type},
            {"error_type", type text},
            {"risk_rank", Int64.Type}
        },
        "en-US"
    )
in
    Typed
