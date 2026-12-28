"""Loading and cleaning the Telco churn data."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and target y (1 = churned)."""
    df = pd.read_csv(path)
    # Brand-new customers (tenure 0) have a blank TotalCharges.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df.pop("Churn") == "Yes").astype(int)
    return df.drop(columns=["customerID"]), y
