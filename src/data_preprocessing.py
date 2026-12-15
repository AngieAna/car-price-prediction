"""
data_preprocessing.py
=====================
Priprema kolona za regresioni model.

U ovom skriptu definišemo:
    - ciljnu promenljivu (price_usd);
    - numeričke, kategorijske i ordinalne kolone koje model koristi;
    - preprocessing pipeline (ColumnTransformer) koji:
        * numeričke kolone popunjava medijanom i skalira (StandardScaler),
        * kategorijske kolone popunjava najčešćom vrednošću i kodira (OneHotEncoder),
        * ordinalnu kolonu condition kodira po prirodnom redosledu (OrdinalEncoder).

Pokretanje (iz glavnog foldera projekta), za proveru pretprocesiranja:
    python -m src.data_preprocessing
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# 📁 Putanja do podataka sa karakteristikama
FEATURES_DATA_PATH = "data/cars_features.csv"

# 🎯 Ciljna promenljiva: ono što model predviđa
TARGET_COLUMN = "price_usd"

# 🔢 Numeričke kolone
#    year i volume_cm3 ne koristimo, jer istu informaciju nose car_age i engine_volume_liters
NUMERIC_FEATURES = [
    "car_age",
    "mileage_km",
    "mileage_per_year",
    "engine_volume_liters",
    "is_newer_car",
    "is_high_mileage",
]

# 🏷️ Kategorijske kolone bez prirodnog redosleda
#    model ne koristimo samostalno, već kroz brand_model (marka + model)
CATEGORICAL_FEATURES = [
    "make",
    "brand_model",
    "fuel_type",
    "transmission",
    "drive_unit",
    "segment",
    "color",
]

# 📶 Ordinalna kolona: stanje automobila ima prirodan redosled
#    for parts (najlošije) < with damage < with mileage (ispravan automobil)
ORDINAL_FEATURES = ["condition"]
CONDITION_ORDER = [["for parts", "with damage", "with mileage"]]

# 🧩 Kategorije sa manje od 10 oglasa spajaju se u zajedničku grupu "retki"
MIN_CATEGORY_FREQUENCY = 10


def get_all_feature_columns() -> list[str]:
    """Vraća sve ulazne kolone koje model koristi."""
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES + ORDINAL_FEATURES


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Deli skup podataka na ulazne karakteristike (X) i ciljnu promenljivu (y)."""
    X = df[get_all_feature_columns()].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def _build_numeric_transformer() -> Pipeline:
    """Numeričke kolone: prazne vrednosti -> medijana, zatim skaliranje."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _build_categorical_transformer() -> Pipeline:
    """Kategorijske kolone: prazne vrednosti -> najčešća vrednost, zatim one-hot kodiranje.

    min_frequency=10: retke kategorije (manje od 10 oglasa) spajaju se u jednu kolonu.
    handle_unknown="infrequent_if_exist": nepoznata kategorija (npr. nova marka)
    tretira se kao retka, umesto da izazove grešku.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=MIN_CATEGORY_FREQUENCY,
            )),
        ]
    )


def _build_ordinal_transformer() -> Pipeline:
    """Ordinalna kolona condition: kodira se kao 0, 1, 2 po redosledu stanja."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=CONDITION_ORDER)),
        ]
    )


def build_preprocessor() -> ColumnTransformer:
    """Spaja sve transformere u jedan ColumnTransformer."""
    return ColumnTransformer(
        transformers=[
            ("num", _build_numeric_transformer(), NUMERIC_FEATURES),
            ("cat", _build_categorical_transformer(), CATEGORICAL_FEATURES),
            ("ord", _build_ordinal_transformer(), ORDINAL_FEATURES),
        ],
        remainder="drop",
    )


def main() -> None:
    """Proverava pretprocesiranje: koliko kolona model dobija posle transformacije."""
    print("📂 Učitavam podatke sa karakteristikama...")
    df = pd.read_csv(FEATURES_DATA_PATH)

    X, y = split_features_and_target(df)
    print(f"   X (ulaz): {X.shape[0]} redova, {X.shape[1]} kolona")
    print(f"   y (cilj): {y.name}")

    print("\n🔧 Primenjujem preprocessing pipeline...")
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    print(f"   Posle pretprocesiranja: {X_transformed.shape[0]} redova, "
          f"{X_transformed.shape[1]} kolona")

    print("\n📊 Broj kolona po grupi:")
    num_count = len(NUMERIC_FEATURES)
    cat_count = len(preprocessor.named_transformers_["cat"]
                    .named_steps["encoder"].get_feature_names_out())
    ord_count = len(ORDINAL_FEATURES)
    print(f"   🔢 numeričke: {num_count}")
    print(f"   🏷️ kategorijske (posle one-hot kodiranja): {cat_count}")
    print(f"   📶 ordinalne: {ord_count}")


if __name__ == "__main__":
    main()