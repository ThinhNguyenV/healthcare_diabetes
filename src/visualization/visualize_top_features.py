import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_top_features():
    print("Đang trực quan hóa mối quan hệ giữa các yếu tố lâm sàng quan trọng nhất và Tái nhập viện...")
    df = pd.read_csv('data/processed/diabetes_cleaned.csv', low_memory=False)

    os.makedirs('reports/figures', exist_ok=True)
    sns.set_theme(style='whitegrid')

    # Tạo bản sao với nhóm số lần nhập viện trước đó để hiển thị rõ ràng
    df['inpatient_bin'] = pd.cut(
        df['number_inpatient'],
        bins=[-1, 0, 1, 2, 4, 100],
        labels=['0', '1', '2', '3-4', '5+']
    )

    top_features = [
        ('inpatient_bin', 'Số lần nhập viện trước đó'),
        ('discharge_group', 'Nơi chuyển / Hình thức xuất viện'),
        ('diag_1_group', 'Nhóm bệnh chẩn đoán chính (ICD-9)'),
        ('admission_source_group', 'Nguồn nhập viện'),
        ('age', 'Nhóm độ tuổi'),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(18, 18))
    axes = axes.flatten()

    for i, (feature, title) in enumerate(top_features):
        grp = df.groupby(feature, observed=False)['readmitted_binary'].mean().reset_index()
        if feature not in ('inpatient_bin', 'age'):
            grp = grp.sort_values(by='readmitted_binary', ascending=False)

        sns.barplot(
            x=feature, y='readmitted_binary', data=grp,
            ax=axes[i], hue=feature, palette='coolwarm', legend=False
        )
        axes[i].set_title(f'Tỷ lệ tái nhập viện (<30 ngày) theo {title}', fontsize=13)
        axes[i].set_ylabel('Tỷ lệ tái nhập viện')
        axes[i].set_xlabel(title)
        axes[i].tick_params(axis='x', rotation=35)

    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig('reports/figures/viz_top_5_features_relationship.png', dpi=150)
    plt.close()

    # Biểu đồ xu hướng theo độ tuổi
    age_order = sorted(df['age'].unique())
    age_rate = df.groupby('age')['readmitted_binary'].mean().reindex(age_order).reset_index()
    plt.figure(figsize=(12, 6))
    sns.lineplot(x='age', y='readmitted_binary', data=age_rate, marker='o', linewidth=2.5)
    plt.title('Xu hướng Tỷ lệ Tái nhập viện (<30 ngày) theo Độ tuổi', fontsize=14)
    plt.ylabel('Tỷ lệ tái nhập viện')
    plt.xlabel('Nhóm độ tuổi')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('reports/figures/viz_age_trend_line.png', dpi=150)
    plt.close()

    print("Đã lưu các biểu đồ: viz_top_5_features_relationship.png và viz_age_trend_line.png")


if __name__ == "__main__":
    visualize_top_features()
