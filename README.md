# Customer Churn ML Lifecycle Project

## Project Overview
This project executes the data preparation and model development phases of the machine learning lifecycle for a customer churn prediction use case.

The goal is to collect and validate a dataset, clean and preprocess it, perform EDA, engineer useful features, train and compare multiple models, tune shortlisted models, evaluate results, and select the best model for deployment readiness.

## Business Problem
The business wants to identify customers who are likely to churn so retention teams can proactively target high-risk customers.

## Success Metrics
Primary metric: F1-score, because churn prediction needs a balance between precision and recall.

Supporting metrics:
- Accuracy
- Precision
- Recall
- ROC-AUC

## Folder Structure
```text
ml_lifecycle_project/
├── data/
│   ├── raw/customer_churn_raw_300.csv
│   └── processed/customer_churn_cleaned.csv
├── docs/
│   ├── ML_Project_Documentation.docx
│   ├── ML_Project_Documentation.md
│   └── jira_closure_comment.txt
├── models/
│   └── best_churn_model.joblib
├── reports/
│   ├── best_params.json
│   ├── classification_report.json
│   ├── confusion_matrix.csv
│   ├── data_quality_summary.json
│   ├── eda_summary.csv
│   ├── final_model_metrics.csv
│   ├── model_comparison_metrics.csv
│   └── EDA charts
├── src/
│   ├── generate_dataset.py
│   ├── prepare_and_train.py
│   └── predict_sample.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\\Scripts\\activate    # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the 300-row source dataset
```bash
python src/generate_dataset.py
```

### 4. Run cleaning, EDA, feature engineering, training, tuning, and evaluation
```bash
python src/prepare_and_train.py
```

### 5. Run sample prediction
```bash
python src/predict_sample.py
```

## Models Compared
- Logistic Regression
- Random Forest
- Gradient Boosting
- Tuned Random Forest

## Final Output
The trained model artifact is saved under:
```text
models/best_churn_model.joblib
```

The evaluation outputs are saved under:
```text
reports/final_model_metrics.csv
```

## Ticket Closure Summary
The task is complete because the dataset was collected and validated, cleaned and preprocessed, EDA was performed, feature engineering was completed, multiple models were trained and compared, hyperparameter tuning was performed, and the final model was selected for deployment readiness.

