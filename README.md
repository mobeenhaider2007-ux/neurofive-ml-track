# Neurofive ML Track

**Week 1 — Exploratory Data Analysis (EDA) on the Titanic Dataset**  
**Week 2 — Data Cleaning & Visualization**  
Neurofive Solutions Internship

## Overview

This repository is the starting track for the Neurofive Solutions ML internship. Week 1 builds strong EDA habits on the classic [Titanic](https://www.kaggle.com/c/titanic) survival dataset. Week 2 applies a justified missing-value strategy, detects outliers, and produces core visualizations that surface which features most influence survival.

## Project structure

```text
neurofive-ml-track/
├── .cursor/
│   └── rules/
│       └── ml-project.mdc
├── data/
│   ├── train.csv                     # Raw Titanic dataset
│   └── cleaned_titanic.csv           # Preprocessed dataset (Week 2 output)
├── notebooks/
│   ├── week1_titanic_eda.ipynb       # Week 1 Notebook
│   └── week2_clean_and_visualize.ipynb # Week 2 Notebook
├── src/
│   ├── __init__.py
│   ├── eda_utils.py                  # Week 1 utilities
│   └── visualization_utils.py        # Reusable cleaning & plotting helpers
├── .gitignore
├── README.md
└── requirements.txt                  # pandas, numpy, jupyter, matplotlib, seaborn
```

## Setup

```bash
# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## Week 1: Exploratory Data Analysis

### Learning objectives

- Load and inspect a real CSV dataset safely
- Summarize shape, dtypes, and descriptive statistics
- Produce a missing-value report with counts and percentages
- Separate numerical vs categorical features
- Document findings as a concise data story for ML preprocessing

### Run the Week 1 notebook

```bash
jupyter notebook notebooks/week1_titanic_eda.ipynb
```

### EDA utilities (`src/eda_utils.py`)

| Function | Purpose |
|----------|---------|
| `load_data(file_path)` | Safely load a CSV into a DataFrame |
| `get_missing_values_report(df)` | Missing counts & % for columns with nulls |
| `categorize_features(df)` | Return `(numerical_columns, categorical_columns)` |

### Expected high-level findings (Titanic)

- Roughly **891 rows × 12 columns** in the training set
- Notable missingness in **Cabin**, **Age**, and **Embarked**
- Mix of numerical (e.g. `Age`, `Fare`, `SibSp`) and categorical (e.g. `Sex`, `Embarked`, `Cabin`) features
- Baseline survival rate near **~38.4%** (imbalanced but usable)

---

## Week 2: Data Cleaning & Visualization

### Cleaning strategy

| Column | Action | Justification |
|--------|--------|---------------|
| `Age` | Median imputation **per `Pclass` × `Sex`** | Age differs by class and gender; group medians preserve that structure better than a global median |
| `Embarked` | Fill with **mode** | Only 2 missing rows; mode is a low-bias categorical fill |
| `Cabin` | **Drop** | >75% missing — too sparse to impute meaningfully at this stage |

Cleaned data is saved to `data/cleaned_titanic.csv`.

### Visualization utilities (`src/visualization_utils.py`)

| Function | Purpose |
|----------|---------|
| `handle_missing_values(df)` | Apply the Age / Embarked / Cabin strategy above |
| `plot_age_boxplot(df)` | Seaborn Age boxplot for outlier detection |
| `plot_feature_distribution(df)` | 2×2 panel: Age hist+KDE, Fare by Pclass, survival by Sex, correlation heatmap |

### Run the Week 2 notebook

```bash
jupyter notebook notebooks/week2_clean_and_visualize.ipynb
```

### Key insights from the 4 visualizations

1. **Age histogram (+ KDE)** — Ages concentrate in the 20–40 range; a long right tail and a few elderly passengers appear as outliers on the boxplot.
2. **Fare by Pclass** — 1st-class fares are much higher and more variable; 3rd-class fares cluster low with occasional expensive outliers.
3. **Survival rate by Sex (and Pclass)** — Females survive at ~**74%** vs males at ~**18%**. 1st-class passengers survive at ~**63%** vs ~**24%** in 3rd class.
4. **Correlation heatmap** — `Survived` relates most strongly (among numerics) to `Pclass` (negative) and `Fare` (positive); sex must be encoded separately but dominates categorical patterns.

### Primary survival determinants: `Sex` & `Pclass`

1. **`Sex` (Gender):** Female passengers had a **~74% survival rate** compared to **~18% for males**. This reflects the "women and children first" maritime protocol during the evacuation.
2. **`Pclass` (Socio-Economic Class):** 1st-class passengers enjoyed a **~63% survival rate**, while 3rd-class passengers dropped to **~24%**. Proximity to upper decks and priority access to lifeboats played a key role.

**Conclusion:** `Sex` is the single strongest binary predictor of survival, closely followed by `Pclass`.

---

## Next steps

Subsequent weeks will cover feature engineering, baseline models, evaluation, and iteration toward a stronger survival classifier.

## License & attribution

Titanic data is commonly distributed via Kaggle’s Titanic competition. Use this track for internship learning and portfolio practice under Neurofive Solutions guidance.
