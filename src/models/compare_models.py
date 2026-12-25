import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


NUMERIC_FEATURES = [
    'age_num', 'time_in_hospital', 'num_lab_procedures', 'num_procedures',
    'num_medications', 'number_outpatient', 'number_emergency',
    'number_inpatient', 'number_diagnoses', 'total_visits',
    'inpatient_ratio', 'service_utilization_score', 'has_prior_inpatient',
    'labs_per_day', 'meds_per_day', 'procedures_per_day',
    'num_meds_active', 'num_meds_changed', 'insulin_changed',
    'a1c_measured', 'a1c_abnormal', 'glu_abnormal',
    'has_diabetes_diag', 'has_circulatory_diag', 'discharge_home',
]

CATEGORICAL_FEATURES = [
    'race', 'gender', 'discharge_disposition_id', 'discharge_group',
    'admission_type_group', 'admission_source_group',
    'medical_specialty_group', 'diag_1_group', 'diag_2_group', 'diag_3_group',
    'max_glu_serum', 'A1Cresult', 'insulin', 'metformin',
    'change', 'diabetesMed',
]


def find_best_threshold(y_true, y_prob):
    """Find probability threshold that maximizes F1-Score on OOF validation predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def compare_models():
    print("Bắt đầu huấn luyện và so sánh các mô hình (Cost-Sensitive + Threshold Tuning + 5-Fold CV)...")
    df = pd.read_csv('data/processed/diabetes_cleaned.csv', low_memory=False)

    # Ép kiểu string cho các cột categorical (bao gồm discharge_disposition_id)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df['readmitted_binary'].astype(int)

    # Chia tập train / test giữ nguyên tỷ lệ nhãn
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    print(f"Train size: {len(X_train)} (positive rate: {y_train.mean():.4%}), scale_pos_weight: {scale_pos_weight:.2f}")

    # Preprocessor dùng chung trong Pipeline (tránh data leakage)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    models = {
        'Logistic Regression': LogisticRegression(
            C=0.5, max_iter=1000, class_weight='balanced', random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=20,
            class_weight='balanced', n_jobs=-1, random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
            reg_alpha=1.0, reg_lambda=2.0, scale_pos_weight=scale_pos_weight,
            eval_metric='logloss', n_jobs=-1, random_state=42
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            max_depth=6, min_child_samples=50, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
            class_weight='balanced', n_jobs=-1, random_state=42, verbose=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    test_preds_df = pd.DataFrame({'y_true': y_test.values})

    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

    for name, clf in models.items():
        print(f"\nĐang huấn luyện & 5-Fold CV cho {name}...")
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', clf),
        ])

        # Out-of-fold probability trên tập train để đánh giá CV và tối ưu ngưỡng quyết định
        oof_prob = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method='predict_proba', n_jobs=-1
        )[:, 1]
        cv_roc_auc = roc_auc_score(y_train, oof_prob)
        best_thresh = find_best_threshold(y_train, oof_prob)

        # Huấn luyện trên toàn bộ tập train và đánh giá trên tập test
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= best_thresh).astype(int)

        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append({
            'Model': name,
            'CV ROC AUC': round(cv_roc_auc, 4),
            'ROC AUC': round(roc_auc, 4),
            'PR AUC': round(pr_auc, 4),
            'Optimal Threshold': round(best_thresh, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-Score': round(f1, 4),
        })

        col_key = name.lower().replace(' ', '_')
        test_preds_df[f'prob_{col_key}'] = y_prob

        model_path = f'models/diabetes_{col_key}_model.pkl'
        joblib.dump(pipeline, model_path)
        print(f"  -> CV AUC: {cv_roc_auc:.4f} | Test ROC AUC: {roc_auc:.4f} | PR AUC: {pr_auc:.4f} | F1: {f1:.4f} (thresh={best_thresh:.3f})")

    results_df = pd.DataFrame(results).sort_values(by='ROC AUC', ascending=False)
    print("\n--- Kết quả so sánh mô hình (Cải tiến) ---")
    print(results_df.to_string(index=False))

    results_df.to_csv('data/processed/model_comparison_results.csv', index=False)
    test_preds_df.to_csv('data/processed/test_predictions.csv', index=False)

    # Biểu đồ so sánh các chỉ số chính
    plot_metrics = ['Precision', 'Recall', 'F1-Score', 'PR AUC', 'ROC AUC']
    results_melted = results_df.melt(
        id_vars='Model', value_vars=plot_metrics, var_name='Metric', value_name='Score'
    )
    plt.figure(figsize=(12, 7))
    sns.set_theme(style='whitegrid')
    ax = sns.barplot(x='Metric', y='Score', hue='Model', data=results_melted)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
    plt.title('So sánh hiệu suất các mô hình (Feature Engineering + Cost-Sensitive + Threshold Tuning)')
    plt.ylim(0, 0.85)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('reports/figures/model_comparison_metrics.png', dpi=150)
    plt.close()

    print("\nĐã lưu kết quả vào data/processed/model_comparison_results.csv và test_predictions.csv")


if __name__ == "__main__":
    compare_models()
