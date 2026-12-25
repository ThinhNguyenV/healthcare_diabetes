import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_curve


def visualize_comparison():
    print("Đang tạo biểu đồ so sánh ROC Curve và Precision-Recall Curve...")
    preds_path = 'data/processed/test_predictions.csv'
    if not os.path.exists(preds_path):
        print("Không tìm thấy test_predictions.csv. Vui lòng chạy compare_models.py trước.")
        return

    df = pd.read_csv(preds_path)
    y_test = df['y_true'].values

    models = {
        'Logistic Regression': 'prob_logistic_regression',
        'Random Forest': 'prob_random_forest',
        'XGBoost': 'prob_xgboost',
        'LightGBM': 'prob_lightgbm',
    }

    os.makedirs('reports/figures', exist_ok=True)
    sns.set_theme(style='whitegrid')

    # 1. ROC Curve
    plt.figure(figsize=(10, 7))
    for name, col in models.items():
        if col not in df.columns:
            continue
        y_prob = df[col].values
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Random (AUC = 0.5000)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('So sánh ROC Curve giữa các mô hình (Sau Feature Engineering & Tuning)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('reports/figures/viz_model_comparison_roc.png', dpi=150)
    plt.close()

    # 2. Precision-Recall Curve (quan trọng với dữ liệu mất cân bằng)
    plt.figure(figsize=(10, 7))
    baseline = y_test.mean()
    for name, col in models.items():
        if col not in df.columns:
            continue
        y_prob = df[col].values
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        plt.plot(rec, prec, linewidth=2, label=f'{name} (PR AUC = {pr_auc:.4f})')

    plt.axhline(baseline, color='k', linestyle='--', alpha=0.7, label=f'Baseline ({baseline:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 0.55])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('So sánh Precision-Recall Curve giữa các mô hình')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('reports/figures/viz_model_comparison_pr.png', dpi=150)
    plt.close()

    print("Đã lưu biểu đồ viz_model_comparison_roc.png và viz_model_comparison_pr.png")


if __name__ == "__main__":
    visualize_comparison()
