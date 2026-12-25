import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


MEDICATION_COLS = [
    'metformin', 'repaglinide', 'nateglinide', 'chlorpropamide',
    'glimepiride', 'acetohexamide', 'glipizide', 'glyburide',
    'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose',
    'miglitol', 'troglitazone', 'tolazamide', 'insulin',
    'glyburide-metformin', 'glipizide-metformin',
    'glimepiride-pioglitazone', 'metformin-rosiglitazone',
    'metformin-pioglitazone'
]


def map_icd9_group(code):
    """Map ICD-9 diagnosis code to clinical disease category (Strack et al., 2014)."""
    if pd.isna(code) or str(code).strip() in ('?', ''):
        return 'Missing'
    code_str = str(code).strip()
    if code_str.startswith(('V', 'E')):
        return 'Other'
    try:
        num = float(code_str)
    except ValueError:
        return 'Other'

    if (390 <= num <= 459) or num == 785:
        return 'Circulatory'
    elif (460 <= num <= 519) or num == 786:
        return 'Respiratory'
    elif (520 <= num <= 579) or num == 787:
        return 'Digestive'
    elif 250 <= num < 251:
        return 'Diabetes'
    elif 800 <= num <= 999:
        return 'Injury'
    elif 710 <= num <= 739:
        return 'Musculoskeletal'
    elif (580 <= num <= 629) or num == 788:
        return 'Genitourinary'
    elif 140 <= num <= 239:
        return 'Neoplasms'
    else:
        return 'Other'


def map_discharge_group(val):
    """Group discharge_disposition_id into clinically meaningful destinations."""
    if val == 1:
        return 'Home'
    elif val in (6, 8):
        return 'Home_Health'
    elif val in (3, 4, 5, 22, 23, 24):
        return 'SNF_Rehab'
    elif val in (2, 15, 27, 28, 29, 30):
        return 'Hospital_Transfer'
    elif val == 7:
        return 'Left_AMA'
    else:
        return 'Other'


def map_admission_type(val):
    if val == 1:
        return 'Emergency'
    elif val == 2:
        return 'Urgent'
    elif val == 3:
        return 'Elective'
    else:
        return 'Other'


def map_admission_source(val):
    if val == 7:
        return 'Emergency_Room'
    elif val in (1, 2, 3):
        return 'Referral'
    elif val in (4, 5, 6, 10, 18, 22, 25):
        return 'Transfer'
    else:
        return 'Other'


def perform_eda():
    print("Bắt đầu EDA, làm sạch và Feature Engineering...")
    df = pd.read_csv('data/raw/diabetes_data_raw.csv', low_memory=False)
    print(f"Kích thước dữ liệu thô: {df.shape}")

    # 1. Chuẩn hóa giá trị thiếu
    df.replace('?', np.nan, inplace=True)

    # 2. Loại bỏ các ca tử vong hoặc chuyển chăm sóc giảm nhẹ (không thể tái nhập viện)
    # discharge_disposition_id: 11, 19, 20, 21 (Expired), 13, 14 (Hospice)
    expired_hospice_ids = [11, 13, 14, 19, 20, 21]
    before_drop = len(df)
    df = df[~df['discharge_disposition_id'].isin(expired_hospice_ids)].copy()
    df = df[df['gender'] != 'Unknown/Invalid'].copy()
    print(f"Đã loại bỏ {before_drop - len(df)} dòng (tử vong/hospice/giới tính không hợp lệ).")

    # 3. Loại bỏ các cột thiếu quá nhiều hoặc chỉ có 1 giá trị duy nhất
    cols_to_drop = ['weight', 'payer_code', 'examide', 'citoglipton']
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

    # 4. Xử lý giá trị thiếu có ý nghĩa lâm sàng (không bỏ dòng một cách lãng phí)
    df['race'] = df['race'].fillna('Unknown')
    df['A1Cresult'] = df['A1Cresult'].fillna('None')
    df['max_glu_serum'] = df['max_glu_serum'].fillna('None')

    top_specialties = df['medical_specialty'].value_counts().nlargest(8).index.tolist()
    df['medical_specialty_group'] = df['medical_specialty'].apply(
        lambda x: 'Missing' if pd.isna(x) else (x if x in top_specialties else 'Other')
    )
    df.drop(columns=['medical_specialty'], inplace=True)

    # 5. Biến mục tiêu nhị phân: tái nhập viện <30 ngày
    df['readmitted_binary'] = (df['readmitted'] == '<30').astype(int)

    # 6. Feature Engineering lâm sàng
    # 6a. Tuổi dạng số (midpoint của từng khoảng 10 năm)
    age_map = {
        '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35,
        '[40-50)': 45, '[50-60)': 55, '[60-70)': 65, '[70-80)': 75,
        '[80-90)': 85, '[90-100)': 95
    }
    df['age_num'] = df['age'].map(age_map)

    # 6b. Nhóm mã bệnh ICD-9 cho 3 chẩn đoán
    df['diag_1_group'] = df['diag_1'].apply(map_icd9_group)
    df['diag_2_group'] = df['diag_2'].apply(map_icd9_group)
    df['diag_3_group'] = df['diag_3'].apply(map_icd9_group)
    df['has_diabetes_diag'] = (
        (df['diag_1_group'] == 'Diabetes') |
        (df['diag_2_group'] == 'Diabetes') |
        (df['diag_3_group'] == 'Diabetes')
    ).astype(int)
    df['has_circulatory_diag'] = (
        (df['diag_1_group'] == 'Circulatory') |
        (df['diag_2_group'] == 'Circulatory') |
        (df['diag_3_group'] == 'Circulatory')
    ).astype(int)

    # 6c. Nhóm hình thức nhập viện / xuất viện
    df['discharge_group'] = df['discharge_disposition_id'].apply(map_discharge_group)
    df['admission_type_group'] = df['admission_type_id'].apply(map_admission_type)
    df['admission_source_group'] = df['admission_source_id'].apply(map_admission_source)
    df['discharge_home'] = (df['discharge_disposition_id'] == 1).astype(int)

    # 6d. Lịch sử sử dụng dịch vụ y tế (Service Utilization)
    df['total_visits'] = df['number_outpatient'] + df['number_emergency'] + df['number_inpatient']
    df['inpatient_ratio'] = df['number_inpatient'] / (df['total_visits'] + 1.0)
    df['service_utilization_score'] = (
        df['number_outpatient'] + 2 * df['number_emergency'] + 3 * df['number_inpatient']
    )
    df['has_prior_inpatient'] = (df['number_inpatient'] > 0).astype(int)

    # 6e. Cường độ điều trị theo ngày nằm viện
    df['labs_per_day'] = df['num_lab_procedures'] / df['time_in_hospital'].clip(lower=1)
    df['meds_per_day'] = df['num_medications'] / df['time_in_hospital'].clip(lower=1)
    df['procedures_per_day'] = df['num_procedures'] / df['time_in_hospital'].clip(lower=1)

    # 6f. Tổng hợp 21 loại thuốc tiểu đường
    med_cols_present = [c for c in MEDICATION_COLS if c in df.columns]
    df['num_meds_active'] = (df[med_cols_present] != 'No').sum(axis=1)
    df['num_meds_changed'] = df[med_cols_present].isin(['Up', 'Down']).sum(axis=1)
    df['insulin_changed'] = df['insulin'].isin(['Up', 'Down']).astype(int)

    # 6g. Chỉ số xét nghiệm đường huyết bất thường
    df['a1c_measured'] = (df['A1Cresult'] != 'None').astype(int)
    df['a1c_abnormal'] = df['A1Cresult'].isin(['>7', '>8']).astype(int)
    df['glu_abnormal'] = df['max_glu_serum'].isin(['>200', '>300']).astype(int)

    # 7. Vẽ biểu đồ EDA cơ bản
    os.makedirs('reports/figures', exist_ok=True)
    sns.set_theme(style='whitegrid')

    plt.figure(figsize=(8, 6))
    sns.countplot(x='readmitted_binary', data=df, hue='readmitted_binary', legend=False)
    plt.title('Phân phối Tái nhập viện (1: <30 ngày, 0: Ngược lại)')
    plt.xlabel('Tái nhập viện trong 30 ngày')
    plt.ylabel('Số lượng bệnh nhân')
    plt.tight_layout()
    plt.savefig('reports/figures/eda_readmission_dist.png')
    plt.close()

    plt.figure(figsize=(12, 6))
    age_order = sorted(df['age'].unique())
    sns.countplot(x='age', hue='readmitted_binary', data=df, order=age_order)
    plt.title('Tái nhập viện theo độ tuổi')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('reports/figures/eda_age_readmission.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.boxplot(x='readmitted_binary', y='num_medications', data=df, hue='readmitted_binary', legend=False)
    plt.title('Số lượng thuốc vs Tái nhập viện')
    plt.tight_layout()
    plt.savefig('reports/figures/eda_meds_readmission.png')
    plt.close()

    # 8. Lưu dữ liệu đã làm sạch và tạo đặc trưng
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/diabetes_cleaned.csv', index=False)
    print(f"Hoàn tất! Số lượng record sau làm sạch: {len(df)}, số cột: {df.shape[1]}")
    print(f"Tỷ lệ tái nhập viện <30 ngày: {df['readmitted_binary'].mean():.4%}")
    print("Đã lưu vào data/processed/diabetes_cleaned.csv")


if __name__ == "__main__":
    perform_eda()
