"""
data_cleaning.py
================
Čišćenje sirovog skupa podataka o polovnim automobilima.

Ulaz:  data/cars.csv          (sirovi podaci)
Izlaz: data/cars_cleaned.csv  (očišćeni podaci)

Koraci čišćenja (odluke su obrazložene u svesci notebooks/01_eda.ipynb):
    1. ujednačavanje naziva kolona
    2. sređivanje tekstualnih vrednosti (razmaci, mala slova)
    3. uklanjanje dupliranih redova
    4. uklanjanje nerealno niskih cena (ispod 100$)
    5. uklanjanje nevalidnih godišta (pre 1950. ili posle referentne godine)
    6. sređivanje kilometraže (nerealne vrednosti -> prazno)
    7. sređivanje zapremine motora (nerealne vrednosti -> prazno, električni -> 0)

Pokretanje (iz glavnog foldera projekta):
    python -m src.data_cleaning
"""

import numpy as np
import pandas as pd

# 📁 Putanje do fajlova
RAW_DATA_PATH = "data/cars.csv"
CLEANED_DATA_PATH = "data/cars_cleaned.csv"

# 📅 Referentna godina: najnovije godište u podacima je 2019,
#    pa su oglasi prikupljeni oko 2019/2020. godine
REFERENCE_YEAR = 2020

# 🎯 Granice za čišćenje (izabrane na osnovu EDA analize)
MIN_PRICE_USD = 100            # ispod ove cene oglas nije realan
MIN_YEAR = 1950                # starija godišta su greške ili retki oldtajmeri
MIN_REALISTIC_MILEAGE = 1_000  # manje od ovoga nije realno za auto stariji od 5 godina
MAX_REALISTIC_MILEAGE = 1_000_000  # 1.000.000+ km su "popunjene" vrednosti (1111111, 9999999...)
MAX_ENGINE_VOLUME = 7_000      # putnički automobili gotovo nikad nemaju veći motor

# ✏️ Novi nazivi kolona koje imaju zagrade ili velika slova
COLUMN_RENAMES = {
    "priceUSD": "price_usd",
    "mileage(kilometers)": "mileage_km",
    "volume(cm3)": "volume_cm3",
}

# 🏷️ Tekstualne (kategorijske) kolone
TEXT_COLUMNS = [
    "make", "model", "condition", "fuel_type", "color",
    "transmission", "drive_unit", "segment",
]


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Ujednačava nazive kolona: bez zagrada, mala slova, donja crta."""
    df = df.rename(columns=COLUMN_RENAMES)
    df.columns = df.columns.str.strip().str.lower()
    return df


def _strip_string_values(df: pd.DataFrame) -> pd.DataFrame:
    """Uklanja razmake sa krajeva i pretvara tekst u mala slova.

    Segment (A, B, C...) ostavljamo velikim slovima, jer se tako obeležava.
    """
    df = df.copy()
    for column in TEXT_COLUMNS:
        df[column] = df[column].str.strip()
        if column != "segment":
            df[column] = df[column].str.lower()
    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Uklanja potpuno iste redove (isti oglas objavljen više puta)."""
    return df.drop_duplicates()


def _remove_invalid_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Uklanja automobile sa nerealno niskom cenom (ispod 100$)."""
    return df[df["price_usd"] >= MIN_PRICE_USD]


def _remove_invalid_years(df: pd.DataFrame) -> pd.DataFrame:
    """Uklanja godišta pre 1950. i posle referentne godine."""
    valid_year = df["year"].between(MIN_YEAR, REFERENCE_YEAR)
    return df[valid_year]


def _clean_mileage(df: pd.DataFrame) -> pd.DataFrame:
    """Sređuje kilometražu.

    - zaokružuje vrednosti na cele kilometre;
    - nerealno malu kilometražu (ispod 1.000 km za auto stariji od 5 godina)
      i nerealno veliku (1.000.000 km i više) pretvara u praznu vrednost.
      Red zadržavamo, a kilometražu kasnije popunjava SimpleImputer.
    """
    df = df.copy()
    df["mileage_km"] = df["mileage_km"].round()

    car_age = REFERENCE_YEAR - df["year"]
    too_low = (df["mileage_km"] < MIN_REALISTIC_MILEAGE) & (car_age > 5)
    too_high = df["mileage_km"] >= MAX_REALISTIC_MILEAGE

    df.loc[too_low | too_high, "mileage_km"] = np.nan
    return df


def _clean_engine_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Sređuje zapreminu motora.

    - zapremina veća od 7.000 cm3 -> prazna vrednost (greška pri unosu);
    - električni automobili nemaju motor sa zapreminom -> 0.
    """
    df = df.copy()
    df.loc[df["volume_cm3"] > MAX_ENGINE_VOLUME, "volume_cm3"] = np.nan
    df.loc[df["fuel_type"] == "electrocar", "volume_cm3"] = 0
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Kompletan pipeline za čišćenje: svaki korak se izvršava redom."""
    df_clean = (
        df
        .pipe(_standardize_column_names)
        .pipe(_strip_string_values)
        .pipe(_remove_duplicates)
        .pipe(_remove_invalid_prices)
        .pipe(_remove_invalid_years)
        .pipe(_clean_mileage)
        .pipe(_clean_engine_volume)
        .reset_index(drop=True)
    )
    return df_clean


def main() -> None:
    """Učitava sirove podatke, čisti ih i čuva očišćeni skup."""
    print("📂 Učitavam sirove podatke...")
    df_raw = pd.read_csv(RAW_DATA_PATH)
    print(f"   Redova pre čišćenja: {len(df_raw)}")

    print("🧹 Čistim podatke...")
    df_cleaned = clean(df_raw)

    print(f"   Redova posle čišćenja: {len(df_cleaned)}")
    print(f"   Uklonjeno redova: {len(df_raw) - len(df_cleaned)}")
    print("\n🕳️ Prazne vrednosti posle čišćenja:")
    print(df_cleaned.isnull().sum()[df_cleaned.isnull().sum() > 0])

    df_cleaned.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"\n💾 Očišćeni podaci sačuvani u: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()