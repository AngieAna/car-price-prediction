"""
model_comparison.py
===================
Poređenje više regresionih algoritama i čuvanje najboljeg (finalnog) modela.

Svi modeli koriste:
    - ISTI preprocessing pipeline (data_preprocessing.py);
    - ISTI skup za učenje i ISTI testni skup (test_size=0.2, random_state=42),
pa je poređenje fer.

Modeli koje poredimo:
    1. Linear Regression                   -> osnovni model (baseline)
    2. Linear Regression (log cene)        -> predviđa logaritam cene, pa ga vraća u dolare
    3. Decision Tree                       -> jedno stablo odlučivanja
    4. Random Forest                       -> mnogo stabala, prosek njihovih predviđanja
    5. Gradient Boosting                   -> stabla koja redom ispravljaju greške prethodnih
    6. Gradient Boosting (podešen, log)    -> 500 dubljih stabala + log cene

Pravilo za izbor finalnog modela:
    1. glavni kriterijum je MAE (prosečna greška u dolarima);
    2. modele čiji je MAE najviše 2% lošiji od najboljeg smatramo praktično jednakim
       (razlika od dvadesetak dolara na automobilu od ~7.000$ nije značajna);
    3. između praktično jednakih biramo model sa manjim RMSE, jer RMSE jače kažnjava
       velike promašaje (npr. kod skupih automobila).

Izlaz:
    models/model_comparison_results.csv  -> tabela sa rezultatima svih modela
    models/car_price_model.joblib        -> finalni (najbolji) model

Pokretanje (iz glavnog foldera projekta):
    python -m src.model_comparison
"""

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.model_evaluation import calculate_metrics
from src.model_training import RANDOM_STATE, build_model_pipeline, load_and_split_data

# 🎯 Modeli sa MAE do 2% lošijim od najboljeg smatramo praktično jednakim
MAE_TOLERANCE = 0.02

# 📁 Putanje
RESULTS_PATH = "models/model_comparison_results.csv"
FINAL_MODEL_PATH = "models/car_price_model.joblib"


def _with_log_target(model):
    """Model uči logaritam cene, a predviđanje se automatski vraća u dolare.

    Cene su jako nakrivljene udesno (mnogo jeftinih, malo jako skupih automobila).
    Logaritam "sabija" velike cene, pa model lakše uči odnos cene i godišta.
    log1p / expm1 su log(1 + x) i obrnuta operacija.
    """
    return TransformedTargetRegressor(
        regressor=model, func=np.log1p, inverse_func=np.expm1
    )


def get_models() -> dict:
    """Vraća sve modele koje poredimo."""
    return {
        "Linear Regression": LinearRegression(),
        "Linear Regression (log cene)": _with_log_target(LinearRegression()),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting (podešen, log cene)": _with_log_target(
            GradientBoostingRegressor(
                n_estimators=500,      # više stabala (podrazumevano je 100)
                max_depth=5,           # dublja stabla hvataju složenije odnose (podrazumevano 3)
                random_state=RANDOM_STATE,
            )
        ),
    }


def main() -> None:
    print("📂 Učitavam i delim podatke...")
    X_train, X_test, y_train, y_test = load_and_split_data()

    results = []
    trained_models = {}

    for name, model in get_models().items():
        print(f"🤖 Treniram: {name}...")
        pipeline = build_model_pipeline(model)

        start = time.time()
        pipeline.fit(X_train, y_train)
        training_time = time.time() - start

        y_pred = pipeline.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)

        results.append({
            "model": name,
            "MAE": round(metrics["MAE"]),
            "RMSE": round(metrics["RMSE"]),
            "MSE": round(metrics["MSE"]),
            "R2": round(metrics["R2"], 3),
            "vreme_treniranja_s": round(training_time, 1),
        })
        trained_models[name] = pipeline
        print(f"   ✅ MAE = {metrics['MAE']:,.0f}$   R² = {metrics['R2']:.3f}   "
              f"({training_time:.1f} s)")

    # 🏆 Tabela rezultata, od najboljeg (najmanji MAE) ka najslabijem
    results_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    print("\n🏆 Poređenje modela (sortirano po MAE):")
    print(results_df.to_string(index=False))
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\n💾 Rezultati sačuvani u: {RESULTS_PATH}")

    # 🥇 Izbor finalnog modela
    lowest_mae = results_df["MAE"].min()
    candidates = results_df[results_df["MAE"] <= lowest_mae * (1 + MAE_TOLERANCE)]
    print(f"\n🤝 Praktično jednaki po MAE (do {MAE_TOLERANCE:.0%} od najboljeg): "
          f"{candidates['model'].tolist()}")
    best_row = candidates.sort_values("RMSE").iloc[0]
    best_name = best_row["model"]

    baseline_mae = results_df.loc[results_df["model"] == "Linear Regression", "MAE"].iloc[0]
    improvement = (baseline_mae - best_row["MAE"]) / baseline_mae * 100

    print(f"\n🥇 Finalni model: {best_name}")
    print(f"   MAE {best_row['MAE']:,}$, RMSE {best_row['RMSE']:,}$, R² {best_row['R2']}")
    print(f"   (Linear Regression: MAE {baseline_mae:,}$) -> greška manja za {improvement:.0f}%")

    # compress=3: Random Forest bez kompresije ima preko 100 MB (GitHub ograničenje)
    joblib.dump(trained_models[best_name], FINAL_MODEL_PATH, compress=3)
    print(f"💾 Finalni model sačuvan u: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()