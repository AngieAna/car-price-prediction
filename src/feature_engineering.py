"""
feature_engineering.py
======================
Pravljenje novih karakteristika (features) od očišćenih podataka.

Ulaz:  data/cars_cleaned.csv   (rezultat skripta data_cleaning.py)
Izlaz: data/cars_features.csv  (očišćeni podaci + nove karakteristike)

Nove karakteristike:
    car_age               starost automobila u trenutku oglasa (2020 - godište)
    mileage_per_year      prosečna kilometraža po godini starosti
    engine_volume_liters  zapremina motora u litrima (1.6 umesto 1600 cm3)
    is_newer_car          1 ako je automobil star 5 godina ili manje, inače 0
    is_high_mileage       1 ako automobil ima preko 300.000 km, inače 0
    brand_model           marka + model (npr. "bmw_6" i "mazda_6" su različiti)

Pokretanje (iz glavnog foldera projekta):
    python -m src.feature_engineering
"""

import pandas as pd

from src.data_cleaning import REFERENCE_YEAR

# 📁 Putanje do fajlova
CLEANED_DATA_PATH = "data/cars_cleaned.csv"
FEATURES_DATA_PATH = "data/cars_features.csv"

# 🎯 Granice za indikatore (izabrane na osnovu EDA analize)
NEWER_CAR_MAX_AGE = 5          # automobil star do 5 godina smatramo novijim
HIGH_MILEAGE_KM = 300_000      # oko 25% automobila ima više od ovoga


def _add_car_age(df: pd.DataFrame) -> pd.DataFrame:
    """Starost automobila u trenutku oglasa.

    Referentna godina je 2020, jer je najnovije godište u podacima 2019.
    """
    df = df.copy()
    df["car_age"] = REFERENCE_YEAR - df["year"]
    return df


def _add_mileage_per_year(df: pd.DataFrame) -> pd.DataFrame:
    """Prosečna kilometraža po godini starosti.

    Automobil sa 200.000 km star 20 godina se vozio malo (10.000 km godišnje),
    a isti automobil star 4 godine mnogo (50.000 km godišnje).
    clip(lower=1) sprečava deljenje nulom kod automobila starih manje od godinu dana.
    Ako kilometraža nedostaje, i ova vrednost ostaje prazna (popunjava je imputer).
    """
    df = df.copy()
    df["mileage_per_year"] = df["mileage_km"] / df["car_age"].clip(lower=1)
    return df


def _add_engine_volume_liters(df: pd.DataFrame) -> pd.DataFrame:
    """Zapremina motora u litrima, kako se uobičajeno navodi u oglasima (npr. 1.6)."""
    df = df.copy()
    df["engine_volume_liters"] = df["volume_cm3"] / 1000
    return df


def _add_indicator_features(df: pd.DataFrame) -> pd.DataFrame:
    """Indikatori (0/1) za novije automobile i automobile sa velikom kilometražom."""
    df = df.copy()
    df["is_newer_car"] = (df["car_age"] <= NEWER_CAR_MAX_AGE).astype(int)
    df["is_high_mileage"] = (df["mileage_km"] > HIGH_MILEAGE_KM).astype(int)
    return df


def _add_brand_model(df: pd.DataFrame) -> pd.DataFrame:
    """Kombinacija marke i modela.

    33 naziva modela postoje kod više marki (npr. "6" je i Mazda 6 i BMW serije 6),
    pa model mora da se posmatra zajedno sa markom.
    """
    df = df.copy()
    df["brand_model"] = df["make"] + "_" + df["model"]
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kompletan pipeline za pravljenje karakteristika."""
    df_features = (
        df
        .pipe(_add_car_age)
        .pipe(_add_mileage_per_year)
        .pipe(_add_engine_volume_liters)
        .pipe(_add_indicator_features)
        .pipe(_add_brand_model)
    )
    return df_features


def main() -> None:
    """Učitava očišćene podatke, pravi karakteristike i čuva rezultat."""
    print("📂 Učitavam očišćene podatke...")
    df_cleaned = pd.read_csv(CLEANED_DATA_PATH)

    print("⚙️ Pravim nove karakteristike...")
    df_features = build_features(df_cleaned)

    new_columns = [c for c in df_features.columns if c not in df_cleaned.columns]
    print(f"   Nove kolone: {new_columns}")
    print("\n📊 Pregled novih numeričkih karakteristika:")
    print(df_features[["car_age", "mileage_per_year", "engine_volume_liters"]]
          .describe().round(1))
    print(f"\n🆕 Novijih automobila (do {NEWER_CAR_MAX_AGE} god.): {df_features['is_newer_car'].sum()}")
    print(f"🛣️ Automobila sa preko {HIGH_MILEAGE_KM:,} km: {df_features['is_high_mileage'].sum()}")
    print(f"🚘 Različitih kombinacija marka+model: {df_features['brand_model'].nunique()}")

    df_features.to_csv(FEATURES_DATA_PATH, index=False)
    print(f"\n💾 Podaci sa karakteristikama sačuvani u: {FEATURES_DATA_PATH}")


if __name__ == "__main__":
    main()