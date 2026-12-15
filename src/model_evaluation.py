"""
model_evaluation.py
===================
Evaluacija sačuvanog regresionog modela na testnom skupu.

Skript:
    1. učitava sačuvani model (.joblib);
    2. pravi predviđanja na ISTOM testnom skupu kao pri treniranju;
    3. računa regresione metrike: MAE, MSE, RMSE i R²;
    4. prikazuje primere predviđanja i najveće greške;
    5. procenjuje cenu primera automobila iz zadatka (VW Golf, 2014).

Pokretanje (iz glavnog foldera projekta):
    python -m src.model_evaluation                                         -> finalni model
    python -m src.model_evaluation models/linear_regression_model.joblib   -> izabrani model
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_cleaning import clean
from src.feature_engineering import build_features
from src.model_training import load_and_split_data

# 📁 Podrazumevani model: finalni model (pravi ga model_comparison.py)
DEFAULT_MODEL_PATH = "models/car_price_model.joblib"

# 🚗 Primer automobila iz zadatka (podaci u originalnom obliku, kao u cars.csv)
EXAMPLE_CAR = {
    "make": "volkswagen",
    "model": "golf",
    "priceUSD": 9990,            # očekivana približna cena iz zadatka
    "year": 2014,
    "condition": "with mileage",
    "mileage(kilometers)": 180000,
    "fuel_type": "diesel",
    "volume(cm3)": 1600,
    "color": "black",
    "transmission": "mechanics",
    "drive_unit": "front-wheel drive",
    "segment": "C",
}


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Računa četiri regresione metrike."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),   # prosečna greška u dolarima
        "MSE": mse,                                   # prosek kvadrata grešaka
        "RMSE": np.sqrt(mse),                         # koren iz MSE, opet u dolarima
        "R2": r2_score(y_true, y_pred),               # koliko model objašnjava razlike u cenama (0–1)
    }


def build_prediction_analysis(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Tabela: stvarna cena, predviđena cena, greška i apsolutna greška."""
    return pd.DataFrame({
        "stvarna_cena": y_true.values,
        "predvidjena_cena": np.round(y_pred),
        "greska": np.round(y_true.values - y_pred),
        "apsolutna_greska": np.round(np.abs(y_true.values - y_pred)),
    })


def predict_example_car(model) -> float:
    """Procena cene automobila iz zadatka.

    Primer prolazi kroz ISTE korake kao i podaci za treniranje:
    čišćenje -> inženjering karakteristika -> model.
    """
    df_example = pd.DataFrame([EXAMPLE_CAR])
    df_example = build_features(clean(df_example))
    return float(model.predict(df_example)[0])


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_PATH
    if not Path(model_path).exists():
        print(f"❌ Model nije pronađen: {model_path}")
        print("   Prvo pokreni: python -m src.model_comparison")
        sys.exit(1)

    print(f"📂 Učitavam model: {model_path}")
    model = joblib.load(model_path)

    # ✂️ Ista podela kao pri treniranju (isti test_size i random_state)
    _, X_test, _, y_test = load_and_split_data()
    y_pred = model.predict(X_test)

    # 📏 Metrike
    metrics = calculate_metrics(y_test, y_pred)
    print(f"\n📏 Metrike na testnom skupu ({len(y_test)} automobila):")
    print(f"   MAE  = {metrics['MAE']:>14,.0f} $   -> model u proseku greši oko {metrics['MAE']:,.0f}$")
    print(f"   MSE  = {metrics['MSE']:>14,.0f}")
    print(f"   RMSE = {metrics['RMSE']:>14,.0f} $   -> veće greške se jače kažnjavaju")
    print(f"   R²   = {metrics['R2']:>14.3f}     -> model objašnjava {metrics['R2'] * 100:.1f}% razlika u cenama")

    # 📋 Primeri predviđanja
    analysis = build_prediction_analysis(y_test, y_pred)
    print("\n📋 Primeri predviđanja (10 nasumičnih automobila):")
    print(analysis.sample(10, random_state=42).to_string(index=False))

    # ❌ Najveće greške
    print("\n❌ 5 najvećih grešaka:")
    print(analysis.sort_values("apsolutna_greska", ascending=False).head(5).to_string(index=False))

    # 💰 Greška u odnosu na cenu automobila
    median_relative_error = (analysis["apsolutna_greska"] / analysis["stvarna_cena"]).median()
    print(f"\n💰 Medijana relativne greške: {median_relative_error * 100:.1f}% od cene automobila")

    # 🚗 Primer iz zadatka
    example_price = predict_example_car(model)
    print("\n🚗 Primer iz zadatka: Volkswagen Golf, 2014, 180.000 km, dizel, 1.6, manuelni")
    print(f"   Procena modela: {example_price:,.0f}$   (zadatak navodi oko {EXAMPLE_CAR['priceUSD']:,}$)")


if __name__ == "__main__":
    main()