# Credit Card Fraud Detection - Anomaly Detection Project

## Project Overview
This project implements anomaly detection for credit card fraud using Local Outlier Factor (LOF) and IsolationForest algorithms on highly imbalanced data.

## Dataset
- **Source**: Kaggle - Credit Card Fraud Detection (mlg-ulb/creditcardfraud)
- **Description**: Highly imbalanced dataset with credit card transactions
- **Size**: ~144 MB (not included in repository due to GitHub file size limits)

### Downloading the Dataset

**Option 1: Using Kaggle API (Recommended)**
```bash
# Install Kaggle API
pip install kaggle

# Set up credentials (download kaggle.json from your Kaggle account)
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

**Option 2: Manual Download**
1. Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click "Download" button
3. Extract `creditcard.csv` to the project directory

## Models
1. **Local Outlier Factor (LOF)** - Measures local deviation relative to neighbors
2. **IsolationForest** - Isolates observations using random feature selection

## Evaluation Metrics
- **PR-AUC** (Precision-Recall Area Under Curve) - Primary metric for imbalanced data
- **ROC-AUC** (Receiver Operating Characteristic Area Under Curve)
- **Precision@K** - Precision at different K values (top K predictions)

## Project Structure
```
├── credit_card_fraud_detection.ipynb  # Main analysis notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore file
└── creditcard.csv                      # Dataset (download separately)
```

## Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/guptapratykshh/Credit-Card-Fraud-Anomaly-Detection.git
   cd Credit-Card-Fraud-Anomaly-Detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset** (see Dataset section above)

4. **Open and run the Jupyter notebook**
   ```bash
   jupyter notebook credit_card_fraud_detection.ipynb
   ```

## 4-Week Milestones

### Week 1: EDA + Scaling + Imbalance Check
- Exploratory Data Analysis
- Class imbalance identification (99.83% legitimate, 0.17% fraudulent)
- Feature scaling using RobustScaler
- Data preparation for modeling

### Week 2: LOF Baseline Implementation
- Local Outlier Factor model implementation
- Contamination parameter tuning
- Evaluation using PR-AUC, ROC-AUC, and Precision@K
- Visualization of results

### Week 3: IsolationForest Comparison + Tuning
- IsolationForest model implementation
- Hyperparameter tuning (n_estimators, max_samples, contamination)
- Model comparison (LOF vs IsolationForest)
- Performance analysis and trade-offs

### Week 4: Alert Policy Memo
- Threshold analysis for different alert volumes
- Precision/recall trade-off analysis
- Alert policy memo with production recommendations
- Policy visualization dashboard

## Key Results

- **Best Model**: IsolationForest (based on PR-AUC)
- **PR-AUC**: ~0.26 (strong performance for highly imbalanced data)
- **ROC-AUC**: ~0.96
- **Alert Scenarios**: Analyzed for 10, 50, 100, 500, 1000 alerts/day

## Outputs

- Complete Jupyter notebook with all analysis
- Alert policy memo (`alert_policy_memo.txt`) - Generated when notebook runs
- Policy analysis visualization (`alert_policy_analysis.png`) - Generated when notebook runs
- Model comparison and evaluation metrics

## Technologies Used

- Python 3.9+
- pandas, numpy
- scikit-learn (LocalOutlierFactor, IsolationForest)
- matplotlib, seaborn
- Jupyter Notebook

## License

This project is for educational purposes. The dataset is from Kaggle (mlg-ulb/creditcardfraud).

## Author

Pratyksh Gupta
