# Dự Án Phân Tích Y Tế: Dự Đoán Nguy Cơ Tái Nhập Viện

Dự án Phân tích Dữ liệu & Machine Learning (Healthcare Analytics), tập trung vào dự đoán nguy cơ **tái nhập viện trong vòng 30 ngày** của bệnh nhân tiểu đường trên bộ dữ liệu **UCI Diabetes 130-US Hospitals**.

## Mục tiêu Dự án
1.  Làm sạch chuẩn lâm sàng (loại bỏ ca tử vong/hospice) và thực hiện **Feature Engineering** chuyên sâu (nhóm mã bệnh ICD-9, lịch sử sử dụng dịch vụ y tế, nơi xuất viện, cường độ dùng thuốc/xét nghiệm).
2.  Xây dựng `Pipeline` chống rò rỉ dữ liệu và so sánh 4 mô hình (**Logistic Regression, Random Forest, XGBoost, LightGBM**) với **Cost-Sensitive Learning**, **5-Fold Stratified CV** và **Threshold Tuning**.
3.  Phân tích **Feature Importance** để xác định các yếu tố nguy cơ lâm sàng cốt lõi.
4.  Thực hiện **Model-Driven Cost-Benefit Analysis (CBA)** dựa trên Lift thực tế của mô hình để đề xuất chiến lược can thiệp tối ưu.

## Cấu trúc Thư mục

```text
healthcare_diabetes/
├── data/
│   ├── raw/                # Dữ liệu thô (diabetes_data_raw.csv)
│   └── processed/          # Dữ liệu đã làm sạch & kết quả (diabetes_cleaned.csv, model_comparison_results.csv, test_predictions.csv, cba_results.csv)
├── models/                 # Các Pipeline mô hình đã huấn luyện (.pkl)
├── reports/
│   ├── Bao_cao_Phan_tich.md# Báo cáo phân tích chi tiết
│   └── figures/            # Các biểu đồ trực quan hóa (.png)
├── src/                    # Mã nguồn Python
│   ├── data_prep/          # Scripts tải, làm sạch dữ liệu & Feature Engineering
│   ├── models/             # Scripts huấn luyện, đánh giá CV, Feature Importance & CBA
│   └── visualization/      # Scripts tạo biểu đồ EDA, ROC/PR Curve & Lift
├── requirements.txt        # Danh sách thư viện phụ thuộc
└── README.md               # File này
```

## Hướng dẫn Thực thi

Để chạy lại toàn bộ dự án trong môi trường ảo:

0.  **Cài đặt thư viện:**
    ```bash
    pip install -r requirements.txt
    ```
1.  **Tải dữ liệu (nếu chưa có dữ liệu thô):**
    ```bash
    python src/data_prep/download_data.py
    ```
2.  **Làm sạch, EDA và Feature Engineering:**
    ```bash
    python src/data_prep/eda_and_cleaning.py
    ```
3.  **Huấn luyện, 5-Fold CV, Threshold Tuning và So sánh Mô hình:**
    ```bash
    python src/models/compare_models.py
    ```
4.  **Phân tích Feature Importance và Model-Driven CBA:**
    ```bash
    python src/models/analyze_lgbm_importance.py
    python src/models/cba_analysis.py
    ```
5.  **Tạo các biểu đồ trực quan hóa:**
    ```bash
    python src/visualization/visualizations.py
    python src/visualization/visualize_comparison.py
    python src/visualization/visualize_top_features.py
    ```

## Kết quả Chính
*   **Hiệu suất mô hình (cải thiện mạnh so với baseline ROC AUC 0.5467):**
    *   **XGBoost:** ROC AUC **0.6766** | F1-Score **0.2886** (tốt nhất về ROC AUC & F1)
    *   **LightGBM:** ROC AUC **0.6751** | PR AUC **0.2320** | Precision **0.2211** (tốt nhất về PR AUC & xếp hạng rủi ro)
    *   **Logistic Regression:** ROC AUC **0.6704** | Recall **0.5064** (cao nhất về độ nhạy)
*   **Yếu tố nguy cơ hàng đầu:** Tỷ lệ/số lần nhập viện trước đó (`inpatient_ratio`, `number_inpatient`), hình thức xuất viện (`discharge_disposition_id`, `discharge_home`), điểm sử dụng dịch vụ y tế (`service_utilization_score`) và nhóm bệnh chính ICD-9 (`diag_1_group`).
*   **Chiến lược kinh tế tối ưu:** **"Gói Chăm sóc Chuyển tiếp (Top 20% LightGBM)"** — bắt đúng **38.49%** ca tái nhập viện (**Lift 1.92x**), đạt **ROI 228.80%** (lợi nhuận ròng **\$915,180/năm** trên quy mô 10,000 bệnh nhân).
