"""Run a sample prediction using the saved model artifact."""

from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"

sample_customer = pd.DataFrame(
    [
        {
            "age": 36,
            "gender": "Female",
            "tenure_months": 8,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
            "monthly_charges": 94.5,
            "total_charges": 756.0,
            "support_tickets": 3,
            "late_payments": 2,
            "streaming_services": 1,
            "paperless_billing": "Yes",
            "avg_charge_per_month": 94.5,
            "is_month_to_month": 1,
            "has_support_issue": 1,
            "payment_risk_flag": 1,
        }
    ]
)

model = joblib.load(MODEL_PATH)
prediction = model.predict(sample_customer)[0]
probability = model.predict_proba(sample_customer)[0][1]

print({"churn_prediction": int(prediction), "churn_probability": round(float(probability), 4)})
