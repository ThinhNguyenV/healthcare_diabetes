import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def map_encoded_to_base_feature(encoded_name, categorical_features):
    """Map ColumnTransformer output name back to its original logical feature name."""
    if encoded_name.startswith('num__'):
        return encoded_name[len('num__'):]
    if encoded_name.startswith('cat__'):
        raw = encoded_name[len('cat__'):]
        # Match longest categorical feature prefix first to avoid partial prefix collisions
        for col in sorted(categorical_features, key=len, reverse=True):
            if raw == col or raw.startswith(col + '_'):
                return col
        return raw
    return encoded_name


def analyze_importance():
    print("Đang phân tích Feature Importance của LightGBM Pipeline...")

    model_path = 'models/diabetes_lightgbm_model.pkl'
    if not os.path.exists(model_path):
        print("Không tìm thấy mô hình LightGBM. Vui lòng chạy compare_models.py trước.")
        return

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps['preprocessor']
    lgbm_model = pipeline.named_steps['model']

    feature_names = preprocessor.get_feature_names_out()
    cat_features = list(preprocessor.transformers_[1][2])

    importance_split = lgbm_model.booster_.feature_importance(importance_type='split')
    importance_gain = lgbm_model.booster_.feature_importance(importance_type='gain')

    raw_df = pd.DataFrame({
        'EncodedFeature': feature_names,
        'Feature': [map_encoded_to_base_feature(f, cat_features) for f in feature_names],
        'Split': importance_split,
        'Gain': importance_gain,
    })

    # Tổng hợp theo nhóm đặc trưng gốc (gom các cột one-hot lại)
    importance_df = (
        raw_df.groupby('Feature', as_index=False)[['Split', 'Gain']]
        .sum()
        .sort_values(by='Gain', ascending=False)
    )
    importance_df['Gain_Pct'] = (importance_df['Gain'] / importance_df['Gain'].sum()) * 100.0

    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    sns.set_theme(style='whitegrid')

    # Trực quan hóa Top 15 theo Gain
    top_gain = importance_df.head(15)
    plt.figure(figsize=(12, 8))
    sns.barplot(
        x='Gain', y='Feature', data=top_gain,
        hue='Feature', palette='viridis', legend=False
    )
    plt.title('Top 15 LightGBM Feature Importance (Gain) - Đóng góp vào dự đoán')
    plt.xlabel('Tổng mức tăng thông tin (Total Gain)')
    plt.ylabel('Đặc trưng')
    plt.tight_layout()
    plt.savefig('reports/figures/lgbm_importance_gain.png', dpi=150)
    plt.close()

    # Trực quan hóa Top 15 theo Split
    top_split = importance_df.sort_values(by='Split', ascending=False).head(15)
    plt.figure(figsize=(12, 8))
    sns.barplot(
        x='Split', y='Feature', data=top_split,
        hue='Feature', palette='magma', legend=False
    )
    plt.title('Top 15 LightGBM Feature Importance (Split) - Tần suất chia nhánh')
    plt.xlabel('Số lần chia (Number of Splits)')
    plt.ylabel('Đặc trưng')
    plt.tight_layout()
    plt.savefig('reports/figures/lgbm_importance_split.png', dpi=150)
    plt.close()

    print("\n--- Top 10 đặc trưng quan trọng nhất (theo Gain) ---")
    print(importance_df[['Feature', 'Gain', 'Gain_Pct']].head(10).to_string(index=False))

    importance_df.to_csv('data/processed/lgbm_importance_analysis.csv', index=False)
    print("\nĐã lưu kết quả phân tích vào data/processed/lgbm_importance_analysis.csv")


if __name__ == "__main__":
    analyze_importance()
