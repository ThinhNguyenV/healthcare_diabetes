# Báo Cáo Dự Án Phân Tích Dữ Liệu Y Tế

## Dự Đoán Nguy Cơ Tái Nhập Viện Trong 30 Ngày Của Bệnh Nhân Tiểu Đường

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Dự án xây dựng hệ thống dự báo nguy cơ **tái nhập viện trong vòng 30 ngày** của bệnh nhân tiểu đường dựa trên bộ dữ liệu **UCI Diabetes 130-US Hospitals (101,766 hồ sơ)** và đánh giá hiệu quả kinh tế của các chiến lược can thiệp lâm sàng.

**Những nâng cấp chính trong phiên bản mới:**
*   **Làm sạch chuẩn lâm sàng & Feature Engineering chuyên sâu:** Loại bỏ các ca tử vong/hospice (`discharge_disposition_id` 11, 13, 14, 19, 20, 21), giữ lại `99,340` hồ sơ hợp lệ; mã hóa chẩn đoán **ICD-9** (`diag_1`, `diag_2`, `diag_3`) thành 9 nhóm bệnh lý; bổ sung thông tin nơi xuất viện, nguồn nhập viện, 21 loại thuốc tiểu đường, xét nghiệm HbA1c/Glucose và các chỉ số sử dụng dịch vụ y tế (`inpatient_ratio`, `service_utilization_score`, `labs_per_day`, `meds_per_day`).
*   **Khắc phục nhược điểm của SMOTE + LabelEncoder:** Chuyển sang `Pipeline` chuẩn (`StandardScaler` + `OneHotEncoder`), kết hợp **Cost-Sensitive Learning** (`class_weight='balanced'` / `scale_pos_weight`), đánh giá bằng **5-Fold Stratified Cross-Validation** và **tối ưu ngưỡng quyết định (Threshold Tuning)** trên out-of-fold predictions (không rò rỉ dữ liệu).
*   **Cải thiện vượt bậc về hiệu suất:**
    *   **ROC AUC** tăng từ **0.5467** lên **0.6766** (+0.130) với **XGBoost** (LightGBM đạt **0.6751** và **PR AUC cao nhất 0.2320**).
    *   **F1-Score** tăng từ **0.1897** lên **0.2886** (+52%), **Precision** tăng từ **0.1367** lên **0.2211** (+62%).
*   **Phân tích Chi phí - Lợi ích gắn với mô hình (Model-Driven CBA):** Thay vì giả định ngẫu nhiên, mô hình LightGBM giúp khoanh vùng **Top 20% bệnh nhân rủi ro cao nhất** và bắt đúng **38.49% tổng số ca tái nhập viện** (**Lift = 1.92x**), nâng **ROI của Gói Chăm sóc Chuyển tiếp lên 228.80%** (lợi nhuận ròng **\$915,180/năm** trên quy mô 10,000 bệnh nhân).

---

## 2. Dữ Liệu và Phương Pháp Luận

### 2.1. Làm Sạch Dữ Liệu Chuẩn Lâm Sàng
*   Loại bỏ `2,426` bản ghi thuộc nhóm bệnh nhân đã tử vong hoặc chuyển chăm sóc giảm nhẹ (hospice) và giới tính `Unknown/Invalid`, còn lại **`99,340` bản ghi** với tỷ lệ tái nhập viện `<30 ngày` là **11.39%**.
*   Loại bỏ các cột thiếu gần như toàn bộ hoặc không có phương sai (`weight`, `payer_code`, `examide`, `citoglipton`).
*   Giữ lại giá trị thiếu mang ý nghĩa lâm sàng (`A1Cresult = 'None'`, `max_glu_serum = 'None'`, `medical_specialty_group = 'Missing'`, `race = 'Unknown'`).

### 2.2. Feature Engineering
Tổng cộng `41` đặc trưng (`25` biến số và `16` biến phân loại) được đưa vào mô hình, nổi bật gồm:
*   **Nhóm bệnh ICD-9:** Phân nhóm `diag_1`, `diag_2`, `diag_3` thành `Circulatory`, `Respiratory`, `Digestive`, `Diabetes`, `Injury`, `Musculoskeletal`, `Genitourinary`, `Neoplasms`, `Other`.
*   **Lịch sử sử dụng dịch vụ y tế:** `total_visits`, `inpatient_ratio`, `service_utilization_score` (`outpatient + 2*emergency + 3*inpatient`), `has_prior_inpatient`.
*   **Hình thức xuất/nhập viện:** `discharge_disposition_id`, `discharge_group`, `discharge_home`, `admission_type_group`, `admission_source_group`.
*   **Cường độ điều trị & Thuốc:** `labs_per_day`, `meds_per_day`, `procedures_per_day`, `num_meds_active`, `num_meds_changed`, `insulin_changed`, `a1c_abnormal`, `glu_abnormal`.

---

## 3. Xây Dựng và So Sánh Mô Hình Dự Báo

Bốn mô hình được huấn luyện trong `sklearn.pipeline.Pipeline` (tránh data leakage), đánh giá qua **5-Fold Stratified CV** và kiểm thử trên tập Holdout Test (20%):

**Bảng 1: So sánh Hiệu suất Mô hình trên Tập Kiểm tra**

| Mô hình | CV ROC AUC | Test ROC AUC | PR AUC | Ngưỡng tối ưu | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.6727** | **0.6766** | 0.2288 | 0.5410 | 0.2101 | 0.4609 | **0.2886** |
| Random Forest | 0.6703 | 0.6753 | 0.2280 | 0.5283 | 0.1964 | 0.4971 | 0.2815 |
| **LightGBM** | 0.6723 | 0.6751 | **0.2320** | 0.5702 | **0.2211** | 0.3818 | 0.2801 |
| Logistic Regression | 0.6628 | 0.6704 | 0.2196 | 0.5237 | 0.1937 | **0.5064** | 0.2802 |

**Nhận xét:**
*   **XGBoost** dẫn đầu về **ROC AUC (0.6766)** và **F1-Score (0.2886)**, trong khi **LightGBM** đạt **PR AUC (0.2320)** và **Precision (0.2211)** cao nhất — đặc biệt hiệu quả khi xếp hạng nhóm bệnh nhân nguy cơ cao nhất (Top 10%–20%).
*   **Logistic Regression** đạt **Recall cao nhất (0.5064)** nhưng Precision thấp hơn, phù hợp nếu cần sàng lọc diện rộng.
*   Điểm CV ROC AUC (`~0.672`) sát với Test ROC AUC (`~0.676`) chứng tỏ mô hình tổng quát hóa tốt, không bị overfitting.

#### Biểu đồ So sánh ROC Curve & Precision-Recall Curve

![So sánh ROC Curve giữa các mô hình](figures/viz_model_comparison_roc.png)

![So sánh Precision-Recall Curve giữa các mô hình](figures/viz_model_comparison_pr.png)

---

## 4. Yếu Tố Nguy Cơ Quan Trọng Nhất (Feature Importance)

Phân tích LightGBM Gain (tổng hợp theo nhóm đặc trưng) chỉ ra các yếu tố lâm sàng quyết định nguy cơ tái nhập viện `<30 ngày`:

1.  **`inpatient_ratio` (11.82% Gain)** & **`number_inpatient` (7.99%)**: Lịch sử nhập viện nội trú trước đó là yếu tố dự báo mạnh nhất.
2.  **`discharge_disposition_id` (7.66%)** & **`discharge_home` (6.17%)**: Nơi bệnh nhân được chuyển tới sau khi xuất viện (về nhà, trung tâm phục hồi chức năng, viện dưỡng lão hay chăm sóc tại nhà) ảnh hưởng trực tiếp tới rủi ro tái nhập viện.
3.  **`service_utilization_score` (7.27%)**: Mức độ sử dụng tổng hợp các dịch vụ cấp cứu/nội trú/ngoại trú.
4.  **`diag_1_group` (4.91%)**: Nhóm bệnh chẩn đoán chính theo mã ICD-9.
5.  **`labs_per_day` (4.89%)** & **`meds_per_day` (4.89%)**: Cường độ xét nghiệm và sử dụng thuốc mỗi ngày nằm viện.

![Top 15 Feature Importance theo Gain](figures/lgbm_importance_gain.png)

---

## 5. Phân Tích Chi Phí - Lợi Ích Gắn Với Mô Hình (Model-Driven CBA)

Dựa trên phân vị rủi ro thực tế từ mô hình **LightGBM** trên tập kiểm tra (quy mô `10,000` bệnh nhân/năm, tỷ lệ tái nhập viện thực tế `11.39%`, chi phí trung bình `\$12,000/ca`):

| Chiến lược | Tỷ lệ can thiệp | Bắt đúng ca tái nhập viện | Lift | Tổng chi phí | Số ca giảm được | Lợi nhuận ròng | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gói Chăm sóc Chuyển tiếp (Top 20% LightGBM)** | **20%** | **38.49%** | **1.92x** | \$400,000 | **109.6** | **\$915,180** | **228.80%** |
| Quản lý ca bệnh Chuyên sâu (Top 10% LightGBM) | 10% | 24.30% | 2.43x | \$500,000 | 83.1 | \$496,577 | 99.32% |
| Tối ưu quy trình xuất viện (100% Bệnh nhân) | 100% | 100.00% | 1.00x | \$500,000 | 57.0 | \$183,411 | 36.68% |
| Can thiệp Diện rộng (Top 40% LightGBM) | 40% | 62.31% | 1.56x | \$1,200,000 | 127.7 | \$332,917 | 27.74% |

![Biểu đồ Cumulative Gains và Lift](figures/viz_lift_gains_chart.png)

**Khuyến nghị triển khai:**
*   Ưu tiên triển khai **Gói Chăm sóc Chuyển tiếp cho Top 20% bệnh nhân rủi ro cao nhất** do mô hình đề xuất (đạt ROI cao nhất **228.80%**, tiết kiệm ròng **\$915,180/năm**).
*   Kết hợp theo dõi sát các bệnh nhân có tiền sử nhập viện nhiều lần (`number_inpatient >= 2`) và bệnh nhân xuất viện tới cơ sở phục hồi chức năng/SNF.

---

## Tài liệu tham khảo

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J.
