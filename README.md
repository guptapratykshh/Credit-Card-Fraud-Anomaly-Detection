# Credit Card Fraud Detection - Anomaly Detection Project

## Project Overview
This project implements anomaly detection for credit card fraud using Local Outlier Factor (LOF) and IsolationForest algorithms on highly imbalanced data.

## Dataset
- **Source**: Kaggle - Credit Card Fraud Detection (mlg-ulb/creditcardfraud)
- **Description**: Highly imbalanced dataset with credit card transactions

## Models
1. Local Outlier Factor (LOF)
2. IsolationForest

## Evaluation Metrics
- PR-AUC (Precision-Recall Area Under Curve)
- ROC-AUC (Receiver Operating Characteristic Area Under Curve)
- Precision@K

## Project Structure
- `credit_card_fraud_detection.ipynb` - Main analysis notebook
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Download dataset from Kaggle (mlg-ulb/creditcardfraud)
3. Open and run the Jupyter notebook

- EDA + scaling + imbalance check
- LOF baseline implementation
- IsolationForest compare + tune
- Policy memo: thresholds & workload


# Create a summary visualization for the memo
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Precision-Recall curve with threshold markers
axes[0, 0].plot(if_recall_tuned if best_model_name == "IsolationForest" else recall,
                if_precision_tuned if best_model_name == "IsolationForest" else precision,
                linewidth=2, label=f'{best_model_name} (PR-AUC = {best_pr_auc:.4f})', color='blue')
axes[0, 0].axhline(y=y_test.mean(), color='r', linestyle='--', 
                   label=f'Baseline = {y_test.mean():.4f}')
# Mark key scenarios
for scenario in [50, 100, 500]:
    row = scenarios_df[scenarios_df['target_daily_alerts']==scenario].iloc[0]
    axes[0, 0].plot(row['recall'], row['precision'], 'ro', markersize=10)
    axes[0, 0].annotate(f"{scenario} alerts/day", 
                       (row['recall'], row['precision']),
                       xytext=(5, 5), textcoords='offset points', fontsize=9)
axes[0, 0].set_xlabel('Recall', fontsize=12)
axes[0, 0].set_ylabel('Precision', fontsize=12)
axes[0, 0].set_title('Precision-Recall Curve with Alert Scenarios', fontsize=14, fontweight='bold')
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(True, alpha=0.3)

# 2. Alert volume vs metrics
ax2 = axes[0, 1]
ax2_twin = ax2.twinx()
line1 = ax2.plot(scenarios_df['target_daily_alerts'], scenarios_df['precision'],
                 'o-', linewidth=2, markersize=8, label='Precision', color='green')
line2 = ax2.plot(scenarios_df['target_daily_alerts'], scenarios_df['recall'],
                 's-', linewidth=2, markersize=8, label='Recall', color='orange')
line3 = ax2_twin.plot(scenarios_df['target_daily_alerts'], scenarios_df['f1_score'],
                      '^-', linewidth=2, markersize=8, label='F1 Score', color='purple')
ax2.set_xlabel('Target Daily Alerts', fontsize=12)
ax2.set_ylabel('Precision / Recall', fontsize=12, color='black')
ax2_twin.set_ylabel('F1 Score', fontsize=12, color='purple')
ax2.set_title('Metrics vs Alert Volume', fontsize=14, fontweight='bold')
ax2.set_xscale('log')
ax2.grid(True, alpha=0.3)
lines = line1 + line2 + line3
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc='best', fontsize=10)

# 3. Confusion matrix for balanced scenario (100 alerts/day)
row_100 = scenarios_df[scenarios_df['target_daily_alerts']==100].iloc[0]
cm_data = [[row_100['tn'], row_100['fp']], 
           [row_100['fn'], row_100['tp']]]
im = axes[1, 0].imshow(cm_data, interpolation='nearest', cmap=plt.cm.Blues)
axes[1, 0].figure.colorbar(im, ax=axes[1, 0])
axes[1, 0].set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=['Legitimate', 'Fraud'], 
               yticklabels=['Legitimate', 'Fraud'],
               title=f'Confusion Matrix (100 alerts/day)\nPrecision: {row_100["precision"]:.3f}, Recall: {row_100["recall"]:.3f}',
               ylabel='True Label', xlabel='Predicted Label')
thresh = cm_data[1][1] / 2.
for i in range(2):
    for j in range(2):
        axes[1, 0].text(j, i, format(cm_data[i][j], 'd'),
                        ha="center", va="center",
                        color="white" if cm_data[i][j] > thresh else "black", fontweight='bold')

# 4. Summary metrics table visualization
summary_data = scenarios_df[['target_daily_alerts', 'precision', 'recall', 'f1_score']].values
axes[1, 1].axis('tight')
axes[1, 1].axis('off')
table = axes[1, 1].table(cellText=summary_data.round(3),
                         colLabels=['Alerts/Day', 'Precision', 'Recall', 'F1'],
                         cellLoc='center',
                         loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)
axes[1, 1].set_title('Summary Metrics by Alert Volume', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('alert_policy_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Policy analysis visualization saved to 'alert_policy_analysis.png'")
