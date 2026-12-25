import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def compute_capture_and_lift(y_true, y_prob, top_fraction):
    """Compute actual readmission capture rate and lift for the top K% highest-risk patients."""
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    n_top = max(1, int(len(y_sorted) * top_fraction))
    captured_positives = y_sorted[:n_top].sum()
    total_positives = y_sorted.sum()
    capture_rate = captured_positives / total_positives if total_positives > 0 else 0.0
    lift = capture_rate / top_fraction if top_fraction > 0 else 0.0
    return capture_rate, lift


def perform_cba():
    print("Đang thực hiện Phân tích Chi phí - Lợi ích (Model-Driven CBA từ LightGBM)...")

    preds_path = 'data/processed/test_predictions.csv'
    if not os.path.exists(preds_path):
        print("Không tìm thấy test_predictions.csv. Vui lòng chạy compare_models.py trước.")
        return

    preds_df = pd.read_csv(preds_path)
    y_true = preds_df['y_true'].values
    y_prob = preds_df['prob_lightgbm'].values

    # Thông số kinh tế (dựa trên dữ liệu y tế Mỹ)
    COST_PER_READMISSION = 12000  # Chi phí trung bình cho 1 ca tái nhập viện ($)
    TOTAL_PATIENTS = 10000        # Quy mô bệnh viện: 10,000 bệnh nhân/năm
    READMISSION_RATE = float(y_true.mean())  # Tỷ lệ tái nhập viện thực tế trên tập test
    EXPECTED_READMISSIONS = TOTAL_PATIENTS * READMISSION_RATE

    # Tính Capture Rate & Lift thực tế từ mô hình LightGBM trên tập kiểm tra
    cap_10, lift_10 = compute_capture_and_lift(y_true, y_prob, 0.10)
    cap_20, lift_20 = compute_capture_and_lift(y_true, y_prob, 0.20)
    cap_40, lift_40 = compute_capture_and_lift(y_true, y_prob, 0.40)

    strategies = [
        {
            'Chiến lược': 'Quản lý ca bệnh Chuyên sâu (Top 10% LightGBM)',
            'coverage': 0.10,
            'capture_rate': cap_10,
            'lift': lift_10,
            'cost_per_patient': 500,
            'effectiveness': 0.30,  # Giảm 30% ca tái nhập viện trong nhóm nguy cơ rất cao
        },
        {
            'Chiến lược': 'Gói Chăm sóc Chuyển tiếp (Top 20% LightGBM)',
            'coverage': 0.20,
            'capture_rate': cap_20,
            'lift': lift_20,
            'cost_per_patient': 200,
            'effectiveness': 0.25,  # Giảm 25% ca tái nhập viện trong nhóm can thiệp
        },
        {
            'Chiến lược': 'Can thiệp Diện rộng (Top 40% LightGBM)',
            'coverage': 0.40,
            'capture_rate': cap_40,
            'lift': lift_40,
            'cost_per_patient': 300,
            'effectiveness': 0.18,
        },
        {
            'Chiến lược': 'Tối ưu quy trình xuất viện (100% Bệnh nhân)',
            'coverage': 1.00,
            'capture_rate': 1.00,
            'lift': 1.00,
            'cost_per_patient': 50,
            'effectiveness': 0.05,
        },
    ]

    rows = []
    for s in strategies:
        total_cost = TOTAL_PATIENTS * s['coverage'] * s['cost_per_patient']
        prevented = EXPECTED_READMISSIONS * s['capture_rate'] * s['effectiveness']
        savings = prevented * COST_PER_READMISSION
        net_benefit = savings - total_cost
        roi = (net_benefit / total_cost) * 100.0
        rows.append({
            'Chiến lược': s['Chiến lược'],
            'Tỷ lệ can thiệp (%)': round(s['coverage'] * 100, 1),
            'Tỷ lệ bắt đúng ca tái nhập viện (%)': round(s['capture_rate'] * 100, 2),
            'Lift': round(s['lift'], 2),
            'Tổng chi phí ($)': round(total_cost, 2),
            'Số ca giảm được': round(prevented, 2),
            'Tổng tiết kiệm ($)': round(savings, 2),
            'Lợi nhuận ròng ($)': round(net_benefit, 2),
            'ROI (%)': round(roi, 2),
        })

    results = pd.DataFrame(rows)
    print(f"\nTỷ lệ tái nhập viện thực tế (Test): {READMISSION_RATE:.2%} (~{EXPECTED_READMISSIONS:.0f} ca / 10,000 bệnh nhân)")
    print(results.to_string(index=False))

    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    results.to_csv('data/processed/cba_results.csv', index=False)

    # Vẽ biểu đồ Cumulative Gains & Lift theo decile của mô hình LightGBM
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    pcts = np.linspace(0.05, 1.0, 20)
    gains = [y_sorted[:max(1, int(len(y_sorted) * p))].sum() / y_sorted.sum() for p in pcts]
    lifts = [g / p for g, p in zip(gains, pcts)]

    sns.set_theme(style='whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(pcts * 100, np.array(gains) * 100, marker='o', linewidth=2, label='LightGBM Model')
    axes[0].plot([0, 100], [0, 100], 'k--', label='Chọn ngẫu nhiên (Baseline)')
    axes[0].axvline(20, color='red', linestyle=':', alpha=0.8, label=f'Top 20% bắt được {cap_20*100:.1f}% ca')
    axes[0].set_title('Biểu đồ Cumulative Gains (Khả năng khoanh vùng nguy cơ)')
    axes[0].set_xlabel('% Bệnh nhân được ưu tiên can thiệp (xếp theo rủi ro)')
    axes[0].set_ylabel('% Ca tái nhập viện thực tế được phát hiện')
    axes[0].legend(loc='lower right')

    axes[1].plot(pcts * 100, lifts, marker='s', color='darkorange', linewidth=2, label='LightGBM Lift')
    axes[1].axhline(1.0, color='k', linestyle='--', label='Baseline (Lift = 1.0)')
    axes[1].set_title('Biểu đồ Lift theo Tỷ lệ Can thiệp')
    axes[1].set_xlabel('% Bệnh nhân được ưu tiên can thiệp')
    axes[1].set_ylabel('Lift (Gấp bao nhiêu lần so với ngẫu nhiên)')
    axes[1].legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('reports/figures/viz_lift_gains_chart.png', dpi=150)
    plt.close()
    print("\nĐã lưu cba_results.csv và biểu đồ reports/figures/viz_lift_gains_chart.png")


if __name__ == "__main__":
    perform_cba()
