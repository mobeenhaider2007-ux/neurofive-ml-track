# Neurofive ML Track

**Week 1 — Exploratory Data Analysis (EDA) on the Titanic Dataset**  
Neurofive Solutions Internship

## Overview

This repository is the starting track for the Neurofive Solutions ML internship. Week 1 focuses on building strong EDA habits: loading real tabular data, profiling structure and quality, quantifying missingness, classifying features, and turning observations into a clear **data story** with preprocessing recommendations for downstream modeling.

The classic [Titanic](https://www.kaggle.com/c/titanic) survival dataset is used as a shared, well-understood benchmark so interns can practice the full analysis loop without getting blocked on data access.

## Project structure

```text
neurofive-ml-track/
├── .cursor/
│   └── rules/
│       └── ml-project.mdc      # Cursor project context rules
├── data/
│   └── train.csv               # Titanic training set
├── notebooks/
│   └── week1_titanic_eda.ipynb # Main Week 1 EDA notebook
├── src/
│   ├── __init__.py
│   └── eda_utils.py            # Reusable EDA helpers
├── .gitignore
├── README.md
└── requirements.txt
```

## Learning objectives (Week 1)

- Load and inspect a real CSV dataset safely
- Summarize shape, dtypes, and descriptive statistics
- Produce a missing-value report with counts and percentages
- Separate numerical vs categorical features
- Document findings as a concise data story for ML preprocessing

## Setup

```bash
# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Run the Week 1 notebook

```bash
jupyter notebook notebooks/week1_titanic_eda.ipynb
```

From the project root, the notebook loads `data/train.csv` and uses helpers from `src/eda_utils.py`.

## EDA utilities (`src/eda_utils.py`)

| Function | Purpose |
|----------|---------|
| `load_data(file_path)` | Safely load a CSV into a DataFrame |
| `get_missing_values_report(df)` | Missing counts & % for columns with nulls |
| `categorize_features(df)` | Return `(numerical_columns, categorical_columns)` |

## Notebook sections

1. **Setup & Imports** — pandas, numpy, and project EDA helpers  
2. **Data Ingestion & Overview** — load data, shape, head, info  
3. **Descriptive Statistics** — numerical and object summaries  
4. **Missing Value Analysis** — structured missingness report  
5. **Feature Classification** — numerical vs categorical lists  
6. **Data Story** — findings and ML preprocessing recommendations  

## Expected high-level findings (Titanic)

- Roughly **891 rows × 12 columns** in the training set  
- Notable missingness in **Cabin**, **Age**, and **Embarked**  
- Mix of numerical (e.g. `Age`, `Fare`, `SibSp`) and categorical (e.g. `Sex`, `Embarked`, `Cabin`) features  
- Baseline survival rate near **~38.4%** (imbalanced but usable)  
- Preprocessing typically includes imputation, encoding categoricals, and careful handling of high-cardinality fields like `Cabin` / `Ticket`

## Next steps

After Week 1 EDA is complete, subsequent weeks will cover feature engineering, baseline models, evaluation, and iteration toward a stronger survival classifier.

## License & attribution

Titanic data is commonly distributed via Kaggle’s Titanic competition. Use this track for internship learning and portfolio practice under Neurofive Solutions guidance.
