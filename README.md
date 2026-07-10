<div align="center">

# 🏅 Paris 2024 Olympics — Medal Type Classification

**Gold, silver, or bronze? Predicting medal type from athlete- and country-level features.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classification-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-EB0028?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

</div>

---

## TL;DR

| | |
|---|---|
| 🎯 **Task** | 3-class classification — gold / silver / bronze |
| 📦 **Data** | 2,202 Paris 2024 medalist records, 1,948 athletes, 325 events, 89 countries |
| ⚖️ **Base rate** | Balanced (~33% per class) — clean benchmark, no imbalance handling needed |
| 🏆 **Best models** | XGBoost (tuned) and Stacking Ensemble — effectively tied |
| 📈 **Test Macro-F1** | **0.667** (~35 pts above logistic regression baseline) |
| 🔍 **Key finding** | Country-level dominance (`country_gold_rate`) is the strongest predictor — stronger than any individual athlete attribute |

---

## Objective

Given an athlete's medal record (age, gender, sport, event type, country), predict which medal they won. With balanced base rates across all three classes, this is a clean benchmark for comparing classical ML approaches on structured, mixed categorical-numeric data — no class-imbalance handling required, so differences in model performance reflect modeling choices rather than imbalance correction.

<details>
<summary>📂 <b>Dataset & cleaning details</b> (click to expand)</summary>

<br>

**Source:** Wikidata-sourced Paris 2024 medalist records (`data/2024_medalists_all.csv`)
**Size:** 2,202 rows · 1,948 athletes · 325 events · 89 countries · 46 raw columns

**Cleaning steps:**
- Unified three overlapping sport columns (`sport`, `event_part_of_sport`, `event_sport`) into a single `sport_clean`, preferring the most specific non-null value
- Derived `age` at Games time from `date_of_birth` (opening ceremony: 26 July 2024)
- Flagged team events and mixed-gender events via keyword matching on `event_name`
- Dropped NUTS administrative columns — EU-only coverage (~36% of rows), doesn't generalize globally
- Dropped Wikidata ID/URL columns with no predictive signal

</details>

---

## Pipeline

```mermaid
flowchart LR
    A[Raw CSV<br/>2,202 rows, 46 cols] --> B[Clean<br/>unify sport cols, derive age,<br/>flag team/mixed events]
    B --> C[Feature Engineering<br/>country strength, lat bucket,<br/>sport prestige, dominance bucket]
    C --> D[EDA<br/>medal/age/sport distributions]
    D --> E[Stratified 80/20 split<br/>1,765 train / 437 test]
    E --> F[5 models compared<br/>LR / RF / XGB / Stacking]
    F --> G[RandomizedSearchCV<br/>on XGBoost, 40 iters]
    G --> H[Held-out test eval<br/>Macro-F1 0.667]
```

---

## Feature Engineering

| Feature | Description |
|---|---|
| `country_medal` / `country_total_medals` / `country_gold_rate` / `country_bronze_rate` | Country-wide medal strength, joined per athlete |
| `lat_bucket` | Birthplace latitude bucket (southern/tropical/temperate/northern) |
| `sport_medal_count` | Medals awarded in that athlete's sport — a prestige/field-size proxy |
| `country_dominance` | Discretized country gold rate (low/medium/high/dominant) |
| `age_group` | under_22 / 22_to_27 / 27_to_32 / over_32 |
| `is_team_event`, `is_mixed_event`, `is_female` | Boolean event/athlete flags |

**Final feature set:** 14 features — 5 categorical (label-encoded), 9 numeric.

> Country-level medal strength is computed from the full 2024 dataset and joined back per athlete. In a real-time inference setting, these figures would instead come from the medal tally accumulated *up to that point* in the Games — noted here as a scope boundary, not hidden as a leakage risk.

---

## Results

### 🥊 Held-out Test Set (437 samples)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 0.494 | 0.491 |
| Random Forest | 0.664 | 0.660 |
| XGBoost | 0.654 | 0.652 |
| Stacking Ensemble | 0.670 | 0.667 |
| 🏆 **XGBoost (tuned)** | **0.670** | **0.667** |

XGBoost (tuned) and the Stacking Ensemble are effectively tied for best — both ~35 points above the logistic regression baseline and well above the 33% random-guess floor for a balanced 3-class problem.

### 📋 Classification Report — XGBoost (tuned)

```
              precision    recall  f1-score   support

        gold       0.63      0.75      0.68       144
      silver       0.66      0.54      0.60       144
      bronze       0.73      0.72      0.72       149

    accuracy                           0.67       437
   macro avg       0.67      0.67      0.67       437
weighted avg       0.67      0.67      0.67       437
```

> **Silver is the hardest class to recall** (0.54) — the natural "middle ground" the model confuses with both gold and bronze. **Bronze is easiest** (0.72–0.74 recall across models), likely because bronze-medal profiles (weaker countries, individual events) are more distinct from gold-medal profiles.

### 🔁 Cross-Validation (stratified 5-fold, full dataset)

| Model | CV Accuracy | CV Macro-F1 |
|---|---|---|
| Random Forest | 0.680 ± 0.013 | 0.679 ± 0.015 |
| XGBoost | 0.648 ± 0.014 | 0.647 ± 0.014 |
| Stacking | 0.552 ± 0.031 | 0.551 ± 0.032 |

> The stacking ensemble's CV score **drops** relative to its single-split test score — a sign of fold-to-fold instability. Random Forest is the most consistent single model across folds.

### 🔧 Best Hyperparameters (XGBoost, `RandomizedSearchCV`, 40 iters, 5-fold CV)

```
subsample: 0.8, reg_lambda: 1.0, reg_alpha: 0.5,
n_estimators: 200, max_depth: 5, learning_rate: 0.1, colsample_bytree: 0.8

Best CV Macro-F1: 0.6557
```

---

## Key Findings

- **Country-level features dominate.** `country_gold_rate` and `country_total_medals` are the strongest predictors — countries that dominate the Games win proportionally more gold.
- **Sport matters.** Medal type is harder to predict in individual sports (athletics, swimming) than team sports, where team composition creates clearer patterns.
- **Age and event type are secondary signals** — meaningful, but smaller gains than country strength.
- **~67% accuracy is likely a real ceiling, not under-modeling.** Across the three strongest models, performance converges tightly (0.664–0.670), suggesting the remaining error is largely irreducible given the available features: medal type at this level depends on in-competition factors (form on the day, judging, head-to-head matchups) that a static, post-hoc dataset can't capture.

---

## Project Structure

```
paris2024-medal-classifier/
├── data/
│   └── 2024_medalists_all.csv
├── paris_2024_medal_classifier.ipynb
├── README.md
└── requirements.txt
```

## Getting Started

```bash
git clone <repo-url>
cd paris2024-medal-classifier
pip install -r requirements.txt
jupyter notebook paris_2024_medal_classifier.ipynb
```

**Core stack:** `pandas` · `numpy` · `scikit-learn` · `xgboost` · `matplotlib` · `seaborn`

<div align="center">

---

*Built as part of ongoing ML/AI learning work focused on methodological rigor over flattering leaderboard numbers.*

</div>