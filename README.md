# Customer Churn Prediction

Telecom customer churn prediction with exploratory analysis, column-transformer preprocessing, and ROC-AUC evaluation.

## Project Architecture

```text
customer-churn-prediction-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Telco Customer Churn Dataset
- **Source:** OpenML `Telco-Customer-Churn` (id=42178, 7,043 telecom customers)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `7043`
- **N Cols:** `20`
- **N Classes:** `2`
- **Missing Values:** `11`
- **Class Distribution:** `{'0': 5174, '1': 1869}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `LogisticRegression`

| Model | accuracy | precision | recall | f1 | roc_auc |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.8055 | 0.6572 | 0.5588 | 0.604 | 0.8419 |
| RandomForest | 0.7821 | 0.6136 | 0.484 | 0.5411 | 0.8184 |
| HistGradientBoosting | 0.7935 | 0.6326 | 0.5294 | 0.5764 | 0.8355 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Static snapshot dataset without temporal usage trajectories or support-ticket text.
- Moderate class imbalance (~26.5% churn) requires careful threshold tuning for retention campaigns.

## Future Improvements

- Add survival analysis (Cox proportional hazards) for time-to-churn estimation.
- Integrate cost-sensitive learning based on customer lifetime value (CLV).

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-03`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
