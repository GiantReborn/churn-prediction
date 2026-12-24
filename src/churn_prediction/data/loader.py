"""Raw Telco churn data loading and cleaning."""

from pathlib import Path

import pandas as pd

from churn_prediction.config import RAW_DATA_DIR


DEFAULT_RAW_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load and perform dataset-level cleaning without fitting transforms."""

    data = pd.read_csv(path or DEFAULT_RAW_PATH).copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges"])
    return data.drop(columns=["customerID"])
