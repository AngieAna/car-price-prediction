# 🚗 Predikcija cene polovnih automobila

Projekat iz mašinskog učenja (regresija): model predviđa **cenu polovnog automobila u dolarima** (`priceUSD`) na osnovu karakteristika kao što su marka, model, godište, kilometraža, zapremina motora, gorivo i menjač.

## 📂 Struktura projekta

```
car-price-prediction/
├── data/
│   ├── cars.csv                     # originalni podaci (56.244 oglasa)
│   ├── cars_cleaned.csv             # podaci posle čišćenja
│   └── cars_features.csv            # podaci sa novim karakteristikama
├── notebooks/
│   ├── 01_eda.ipynb                 # istraživačka analiza podataka (EDA)
│   └── 02_model_results.ipynb       # rezultati, evaluacija i tumačenje modela
├── src/
│   ├── data_cleaning.py             # čišćenje podataka
│   ├── feature_engineering.py       # kreiranje novih karakteristika
│   ├── data_preprocessing.py        # pretprocesiranje (ColumnTransformer)
│   ├── model_training.py            # treniranje osnovnog modela (Linear Regression)
│   ├── model_evaluation.py          # evaluacija modela i primer predviđanja
│   └── model_comparison.py          # poređenje modela i čuvanje finalnog modela
├── models/
│   ├── car_price_model.joblib       # finalni model
│   ├── linear_regression_model.joblib
│   └── model_comparison_results.csv # rezultati poređenja modela
├── README.md
└── requirements.txt
```

## 📊 Podaci

Skup podataka `cars.csv` sadrži **56.244 oglasa** i 12 kolona:
`make`, `model`, `priceUSD`, `year`, `condition`, `mileage(kilometers)`, `fuel_type`, `volume(cm3)`, `color`, `transmission`, `drive_unit`, `segment`.

Ciljna promenljiva je **`priceUSD`**. Cene su od 48$ do 235.235$, a medijana je 5.350$.

## ⚙️ Instalacija

```bash
git clone https://github.com/AngieAna/car-price-prediction.git
cd car-price-prediction
pip install -r requirements.txt
```

## ▶️ Pokretanje

Sve skripte se pokreću iz **glavnog foldera projekta**, ovim redom:

```bash
python -m src.data_cleaning          # data/cars.csv -> data/cars_cleaned.csv
python -m src.feature_engineering    # -> data/cars_features.csv
python -m src.data_preprocessing     # provera pretprocesiranja (14 -> 657 kolona)
python -m src.model_training         # osnovni model: Linear Regression
python -m src.model_comparison       # poređenje 6 modela + čuvanje finalnog modela
python -m src.model_evaluation       # evaluacija finalnog modela + primer VW Golf
```

Sveske u folderu `notebooks/` se otvaraju u Jupyter-u ili VS Code-u. Sveska `02_model_results.ipynb` ne trenira modele, nego učitava sačuvani finalni model i rezultate poređenja.

## 🔍 Istraživačka analiza (EDA)

- Cena je jako **desno asimetrična** (prosek 7.415$ > medijana 5.350$), pa je MAE glavna metrika.
- **Godište** ima najjaču vezu sa cenom (Spearman 0,86), a veza nije linearna: cena raste eksponencijalno za novija godišta.
- Pronađene su nerealne vrednosti: automobil iz 1910. godine, kilometraže kao 9.999.999 km, zapremina motora do 20.000 cm³.
- 47 električnih automobila su tačno 47 redova bez zapremine motora.

## 🧹 Čišćenje podataka

- uklonjeni duplikati, cene ispod 100$ i godišta pre 1950 (56.244 → **56.148** oglasa)
- nerealne kilometraže (ispod 1.000 km za automobile starije od 5 godina, 1.000.000 km i više) → `NaN`
- zapremina motora preko 7.000 cm³ → `NaN`, a kod električnih automobila → 0
- `NaN` vrednosti se ne brišu, nego se popunjavaju u pretprocesiranju

## 🛠️ Nove karakteristike

| Karakteristika | Opis |
|---|---|
| `car_age` | starost automobila (referentna godina 2020, jer su najnoviji oglasi iz 2019) |
| `mileage_per_year` | prosečna kilometraža po godini |
| `engine_volume_liters` | zapremina motora u litrima |
| `is_newer_car` | automobil star 5 godina ili manje |
| `is_high_mileage` | kilometraža preko 300.000 km |
| `brand_model` | kombinacija marke i modela |

## 🔄 Pretprocesiranje

`ColumnTransformer` sa tri grupe kolona:
- **numeričke**: `SimpleImputer(median)` + `StandardScaler`
- **kategorijske**: `SimpleImputer(most_frequent)` + `OneHotEncoder` (retke kategorije, sa manje od 10 oglasa, spajaju se u jednu)
- **ordinalna** `condition`: `OrdinalEncoder` (for parts < with damage < with mileage)

Podela podataka: 80% trening (44.918), 20% test (11.230), `random_state=42`.

## 🏆 Poređenje modela

| Model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Random Forest | 1.075 | 2.699 | 0,893 |
| **Gradient Boosting (podešen, log cene)** | **1.085** | **2.529** | **0,906** |
| Linear Regression (log cene) | 1.279 | 3.296 | 0,840 |
| Decision Tree | 1.431 | 3.721 | 0,796 |
| Gradient Boosting | 1.499 | 2.987 | 0,869 |
| Linear Regression | 2.147 | 4.257 | 0,733 |

### 🥇 Finalni model: Gradient Boosting (podešen, log cene)

`GradientBoostingRegressor(n_estimators=500, max_depth=5)` sa logaritmom cene (`TransformedTargetRegressor`, `log1p` / `expm1`).

Random Forest ima za 10$ manji MAE, ali je razlika manja od 1%, pa su modeli praktično jednaki. Pravilo izbora u `model_comparison.py`: **ako su modeli u okviru 2% od najboljeg MAE, bira se onaj sa najmanjim RMSE.** Gradient Boosting ima:
- manji RMSE (2.529$ prema 2.699$), odnosno manje velikih promašaja
- veći R² (0,906 prema 0,893)
- 4 puta kraće treniranje (72 s prema 284 s)
- mnogo manji fajl (oko 0,6 MB prema oko 72 MB)

## 📏 Evaluacija finalnog modela

| Metrika | Vrednost |
|---|---|
| MAE | 1.085$ |
| MSE | 6.396.019 |
| RMSE | 2.529$ |
| R² | 0,906 |
| Medijana relativne greške | 13% |

- Greška je **49% manja** nego kod osnovne linearne regresije.
- Model je najprecizniji za automobile od 5.000$ do 20.000$ (oko 10% greške), a najslabiji za automobile do 1.000$ i preko 40.000$.
- Najvažnije karakteristike su **starost automobila** (76%) i **zapremina motora** (10,5%).

### Primer predviđanja

| Stvarna cena ($) | Predviđena cena ($) | Greška ($) |
|---|---|---|
| 6.650 | 7.385 | −735 |
| 5.300 | 5.324 | −24 |
| 1.100 | 1.078 | 22 |
| 13.950 | 13.129 | 821 |
| 2.900 | 2.674 | 226 |

### 🚙 VW Golf 2014 (primer iz zadatka)

Dizel 1,6 l, manuelni menjač, 180.000 km: **predviđena cena 12.614$** (očekivano oko 9.990$).
U podacima ima 15 oglasa za Golf 2014, sa cenama od 10.100$ do 14.260$ (medijana 11.600$), pa je predviđanje unutar raspona stvarnih cena.

## ⚠️ Ograničenja i moguća poboljšanja

- U podacima nema informacija o opremi, kvarovima i broju vlasnika.
- Za veoma jeftine i veoma skupe automobile greška je veća, jer takvih oglasa ima malo.
- Moguća poboljšanja: `GridSearchCV` / `RandomizedSearchCV` i više podataka o skupim automobilima.

## 🧰 Tehnologije

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter

## 👩‍💻 Autor

Ana Tanasijević
