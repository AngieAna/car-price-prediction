"""
model_training.py
=================
Treniranje osnovnog (baseline) regresionog modela i njegovo čuvanje.

Kao prvi model koristimo Linear Regression: jednostavan je, brz i lako se tumači.
Služi kao "početna tačka" sa kojom kasnije poredimo složenije modele
(skript model_comparison.py).

Ulaz:  data/cars_features.csv
Izlaz: models/linear_regression_model.joblib  (ceo pipeline: pretprocesiranje + model)

Pokretanje (iz glavnog foldera projekta):
    python -m src.model_training
"""

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_preprocessing import build_preprocessor, split_features_and_target

# 📁 Putanje
DATA_PATH = "data/cars_features.csv"
MODEL_PATH = "models/linear_regression_model.joblib"

# ✂️ Podela podataka: ISTA podešavanja koristimo u svim skriptovima,
#    da bi svi modeli bili ocenjeni na potpuno istom testnom skupu
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_split_data() -> tuple:
    """Učitava podatke i deli ih na skup za učenje (80%) i testni skup (20%)."""
    df = pd.read_csv(DATA_PATH)
    X, y = split_features_and_target(df)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def build_model_pipeline(model) -> Pipeline:
    """Spaja pretprocesiranje i regresioni model u jedan Pipeline.

    Prednost: sačuvani fajl sadrži CEO postupak, pa model može direktno
    da primi podatke o automobilu, bez ručne pripreme kolona.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def main() -> None:
    print("📂 Učitavam i delim podatke...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"   📚 Skup za učenje: {len(X_train)} automobila")
    print(f"   🧪 Testni skup:    {len(X_test)} automobila")

    print("\n🤖 Treniram Linear Regression...")
    model = build_model_pipeline(LinearRegression())
    model.fit(X_train, y_train)

    # 🔮 Kratka provera: predviđanje za 5 automobila iz testnog skupa
    sample = X_test.head(5)
    predictions = model.predict(sample)
    print("\n🔮 Prvih 5 predviđanja na testnom skupu:")
    for actual, predicted in zip(y_test.head(5), predictions):
        print(f"   stvarna cena: {actual:>7.0f}$   predviđena: {predicted:>7.0f}$")

    # compress=3 smanjuje veličinu fajla (važno jer GitHub prima fajlove do 100 MB)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"\n💾 Model sačuvan u: {MODEL_PATH}")


if __name__ == "__main__":
    main()