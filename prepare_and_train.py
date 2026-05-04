"""Clean data, run EDA, engineer features, train/tune/evaluate ML models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "customer_churn_raw_300.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "customer_churn_cleaned.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_SEED = 42
TARGET = "churn"
ID_COLUMN = "customer_id"


def load_data() -> pd.DataFrame:
    """Load source dataset from the raw data folder."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")
    return pd.read_csv(RAW_PATH)


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean duplicates, invalid values, inconsistent categories, and outliers."""
    quality_summary: Dict[str, int] = {
        "input_rows": len(df),
        "duplicate_rows_before": int(df.duplicated().sum()),
        "missing_values_before": int(df.isna().sum().sum()),
    }

    df = df.drop_duplicates().copy()

    # Standardize inconsistent category values.
    df["contract_type"] = df["contract_type"].replace({"month to month": "Month-to-month"})
    df["payment_method"] = df["payment_method"].replace({"Electronic Check": "Electronic check"})

    # Convert invalid numeric values to missing so the imputer can handle them.
    df.loc[(df["age"] < 18) | (df["age"] > 90), "age"] = np.nan
    df.loc[(df["tenure_months"] < 0) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[(df["monthly_charges"] < 0) | (df["monthly_charges"] > 180), "monthly_charges"] = np.nan
    df.loc[df["total_charges"] < 0, "total_charges"] = np.nan

    # Fill missing numeric values with median and categorical values with mode.
    numeric_cols = df.select_dtypes(include=["number"]).columns.drop(TARGET)
    categorical_cols = df.select_dtypes(include=["object"]).columns.drop(ID_COLUMN)

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Cap high-end outliers using IQR rule for model stability.
    for col in ["monthly_charges", "total_charges", "support_tickets", "late_payments"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)

    # Feature engineering.
    df["avg_charge_per_month"] = (df["total_charges"] / df["tenure_months"].replace(0, np.nan)).fillna(df["monthly_charges"])
    df["is_month_to_month"] = (df["contract_type"] == "Month-to-month").astype(int)
    df["has_support_issue"] = (df["support_tickets"] > 0).astype(int)
    df["payment_risk_flag"] = (df["late_payments"] >= 2).astype(int)

    quality_summary.update(
        {
            "output_rows": len(df),
            "missing_values_after": int(df.isna().sum().sum()),
            "duplicates_after": int(df.duplicated().sum()),
        }
    )
    return df, quality_summary


def save_eda_outputs(df: pd.DataFrame) -> None:
    """Create basic EDA outputs as CSV and charts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df.describe(include="all").transpose().to_csv(REPORTS_DIR / "eda_summary.csv")
    df.groupby("contract_type")[TARGET].mean().reset_index(name="churn_rate").to_csv(REPORTS_DIR / "churn_by_contract.csv", index=False)
    df.groupby("internet_service")[TARGET].mean().reset_index(name="churn_rate").to_csv(REPORTS_DIR / "churn_by_internet_service.csv", index=False)

    plt.figure(figsize=(7, 4))
    df["monthly_charges"].hist(bins=20)
    plt.title("Monthly Charges Distribution")
    plt.xlabel("Monthly Charges")
    plt.ylabel("Customer Count")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "monthly_charges_distribution.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    df.groupby("contract_type")[TARGET].mean().plot(kind="bar")
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "churn_rate_by_contract.png")
    plt.close()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing for numeric and categorical features."""
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluate a trained model with common classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model.named_steps["classifier"], "predict_proba") else y_pred

    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }


def train_models(df: pd.DataFrame) -> Tuple[pd.DataFrame, Pipeline]:
    """Train baseline models, tune shortlisted model, and save final model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=[TARGET, ID_COLUMN])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_SEED, n_estimators=50, max_depth=6),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED, n_estimators=50, max_depth=2),
    }

    results = []
    trained_models: Dict[str, Pipeline] = {}
    for name, classifier in candidates.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])
        pipeline.fit(X_train, y_train)
        results.append(evaluate_model(name, pipeline, X_test, y_test))
        trained_models[name] = pipeline

    metrics_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False)
    metrics_df.to_csv(REPORTS_DIR / "model_comparison_metrics.csv", index=False)

    # Hyperparameter tuning on Random Forest as the shortlisted robust model.
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=RANDOM_SEED, n_estimators=50, max_depth=6)),
        ]
    )
    param_grid = {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [4, 6, None],
        "classifier__min_samples_split": [2, 5],
    }
    grid = GridSearchCV(rf_pipeline, param_grid=param_grid, cv=3, scoring="f1", n_jobs=1)
    grid.fit(X_train, y_train)
    tuned_model = grid.best_estimator_
    tuned_result = evaluate_model("Random Forest Tuned", tuned_model, X_test, y_test)

    final_metrics = pd.concat([metrics_df, pd.DataFrame([tuned_result])], ignore_index=True).sort_values(
        by="f1_score", ascending=False
    )
    final_metrics.to_csv(REPORTS_DIR / "final_model_metrics.csv", index=False)

    y_pred = tuned_model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    with open(REPORTS_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
        REPORTS_DIR / "confusion_matrix.csv"
    )

    with open(REPORTS_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(grid.best_params_, f, indent=2)

    joblib.dump(tuned_model, MODELS_DIR / "best_churn_model.joblib")
    return final_metrics, tuned_model


def main() -> None:
    raw_df = load_data()
    cleaned_df, quality_summary = clean_data(raw_df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEAN_PATH, index=False)

    save_eda_outputs(cleaned_df)
    metrics_df, _ = train_models(cleaned_df)

    with open(REPORTS_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(quality_summary, f, indent=2)

    print("Data preparation and model development completed.")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
