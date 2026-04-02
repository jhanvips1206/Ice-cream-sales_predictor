from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ice-cream.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    if "Temperature" not in data.columns or "IceCreamsSold" not in data.columns:
        raise ValueError("Dataset must contain Temperature and IceCreamsSold columns.")

    features = data[["Temperature"]]
    target = data["IceCreamsSold"]

    model = LinearRegression()
    model.fit(features, target)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()