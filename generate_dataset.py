"""Generate a realistic 300-row customer churn dataset with intentional data quality issues."""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "customer_churn_raw_300.csv"

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> None:
    n = 298
    customer_ids = [f"CUST-{10000 + i}" for i in range(n)]

    age = np.clip(np.random.normal(39, 12, n).round(), 18, 72).astype(int)
    gender = np.random.choice(["Male", "Female", "Other"], n, p=[0.48, 0.49, 0.03])
    contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.27, 0.18])
    internet_service = np.random.choice(["Fiber optic", "DSL", "No"], n, p=[0.48, 0.38, 0.14])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n,
        p=[0.36, 0.18, 0.24, 0.22],
    )
    tenure_months = np.clip(np.random.gamma(shape=2.2, scale=14, size=n).round(), 1, 72).astype(int)
    monthly_charges = np.round(
        np.random.normal(70, 22, n)
        + np.where(internet_service == "Fiber optic", 18, 0)
        - np.where(internet_service == "No", 28, 0),
        2,
    )
    monthly_charges = np.clip(monthly_charges, 18, 140)
    support_tickets = np.random.poisson(1.2, n)
    late_payments = np.random.poisson(0.8, n)
    streaming_services = np.random.choice([0, 1], n, p=[0.42, 0.58])
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.64, 0.36])
    total_charges = np.round(monthly_charges * tenure_months + np.random.normal(0, 90, n), 2)
    total_charges = np.clip(total_charges, 20, None)

    churn_score = (
        -2.1
        + 1.05 * (contract_type == "Month-to-month")
        + 0.65 * (internet_service == "Fiber optic")
        + 0.55 * (payment_method == "Electronic check")
        + 0.35 * paperless_billing.astype(str).__eq__("Yes")
        + 0.22 * support_tickets
        + 0.18 * late_payments
        + 0.012 * (monthly_charges - 65)
        - 0.025 * tenure_months
        - 0.35 * (contract_type == "Two year")
    )
    churn_probability = sigmoid(churn_score)
    churn = np.random.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "gender": gender,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "late_payments": late_payments,
            "streaming_services": streaming_services,
            "paperless_billing": paperless_billing,
            "churn": churn,
        }
    )

    # Add intentional data quality issues for the cleaning pipeline to fix.
    for col in ["age", "monthly_charges", "total_charges", "contract_type", "payment_method"]:
        missing_idx = np.random.choice(df.index, size=5, replace=False)
        df.loc[missing_idx, col] = np.nan

    df.loc[7, "monthly_charges"] = 420.0  # outlier
    df.loc[23, "age"] = 115  # outlier
    df.loc[44, "tenure_months"] = -3  # inconsistent record
    df.loc[77, "contract_type"] = "month to month"  # inconsistent category
    df.loc[88, "payment_method"] = "Electronic Check"  # inconsistent case

    # Duplicate two rows, then trim back to exactly 300 rows.
    df = pd.concat([df, df.iloc[[5, 15]]], ignore_index=True)

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"Generated dataset: {RAW_PATH}")
    print(f"Rows: {len(df)}, Columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
