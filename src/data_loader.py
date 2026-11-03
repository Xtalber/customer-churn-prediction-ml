"""Data loader for Customer Churn Prediction (Telco Customer Churn)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_openml(data_id=42178, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target_col = "Churn" if "Churn" in df.columns else df.columns[-1]
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[target_col] = df[target_col].astype(str).str.strip().map(
        lambda v: 1 if v.lower() in {"yes", "1", "true"} else 0
    )
    return df, target_col
