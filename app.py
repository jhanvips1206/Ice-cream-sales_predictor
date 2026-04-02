from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ice-cream.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"

app = Flask(__name__)
app.secret_key = "ice-cream-sales-predictor"


def train_and_save_model() -> None:
    from sklearn.linear_model import LinearRegression

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    if "Temperature" not in data.columns or "IceCreamsSold" not in data.columns:
        raise ValueError("Dataset must contain Temperature and IceCreamsSold columns.")

    features = data[["Temperature"]]
    target = data["IceCreamsSold"]

    model = LinearRegression()
    model.fit(features, target)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


def load_model():
    if not MODEL_PATH.exists():
        train_and_save_model()
    return joblib.load(MODEL_PATH)


def predict_sales(temperature: float) -> float:
    model = load_model()
    input_frame = pd.DataFrame([[temperature]], columns=["Temperature"])
    prediction = model.predict(input_frame)[0]
    return max(0.0, float(prediction))


@app.route("/")
def index():
    return render_template("index.html", prediction=None, temperature=None)


@app.route("/predict", methods=["POST"])
def predict():
    temperature_raw = request.form.get("temperature", "").strip()

    try:
        temperature = float(temperature_raw)
    except ValueError:
        flash("Enter a valid numeric temperature.", "danger")
        return redirect(url_for("index"))

    prediction = predict_sales(temperature)
    return render_template(
        "index.html",
        prediction=round(prediction, 2),
        temperature=temperature,
    )


if __name__ == "__main__":
    load_model()
    app.run(debug=True)