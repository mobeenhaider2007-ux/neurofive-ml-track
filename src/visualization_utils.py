"""Reusable data-cleaning and visualization helpers for Week 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Default output directory for saved figures
FIGURES_DIR = Path("notebooks") / "figures"


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and drop high-missingness columns.

    Strategy:
        - ``Age``: median within each ``Pclass`` × ``Sex`` group
        - ``Embarked``: overall mode
        - ``Cabin``: drop (typically >75% missing)

    Args:
        df: Raw Titanic DataFrame.

    Returns:
        Cleaned copy of the DataFrame.
    """
    cleaned = df.copy()

    # Age: group-wise median imputation preserves class/sex age structure
    cleaned["Age"] = cleaned.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda series: series.fillna(series.median())
    )

    # Embarked: only a few missing rows — fill with most common port
    embarked_mode = cleaned["Embarked"].mode(dropna=True)
    if len(embarked_mode) > 0:
        cleaned["Embarked"] = cleaned["Embarked"].fillna(embarked_mode.iloc[0])

    # Cabin: too sparse to impute meaningfully for this stage
    if "Cabin" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Cabin"])

    return cleaned


def plot_age_boxplot(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> None:
    """Create and save a Seaborn boxplot of Age to flag outliers.

    Args:
        df: DataFrame containing an ``Age`` column.
        save_path: Optional path for the saved figure. Defaults to
            ``notebooks/figures/age_boxplot.png``.
    """
    if save_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        save_path = FIGURES_DIR / "age_boxplot.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(y=df["Age"], ax=ax, color="steelblue")
    ax.set_title("Age Distribution — Outlier Detection")
    ax.set_ylabel("Age (years)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_feature_distribution(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> None:
    """Generate a 2×2 panel of core feature visualizations.

    Panels:
        1. Histogram of Age with KDE overlay
        2. Boxplot of Fare by Pclass
        3. Bar chart of survival rate by Sex
        4. Heatmap of numerical feature correlations

    Args:
        df: Cleaned Titanic DataFrame.
        save_path: Optional path for the saved figure. Defaults to
            ``notebooks/figures/feature_distributions.png``.
    """
    if save_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        save_path = FIGURES_DIR / "feature_distributions.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1 — Age histogram + KDE
    sns.histplot(df["Age"].dropna(), kde=True, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Age Distribution (with KDE)")
    axes[0, 0].set_xlabel("Age")
    axes[0, 0].set_ylabel("Count")

    # 2 — Fare by passenger class
    sns.boxplot(data=df, x="Pclass", y="Fare", ax=axes[0, 1], palette="Set2")
    axes[0, 1].set_title("Fare Distribution by Pclass")
    axes[0, 1].set_xlabel("Passenger Class")
    axes[0, 1].set_ylabel("Fare")

    # 3 — Survival rate by sex
    survival_by_sex = df.groupby("Sex")["Survived"].mean().reset_index()
    sns.barplot(
        data=survival_by_sex,
        x="Sex",
        y="Survived",
        ax=axes[1, 0],
        palette="pastel",
    )
    axes[1, 0].set_title("Survival Rate by Sex")
    axes[1, 0].set_xlabel("Sex")
    axes[1, 0].set_ylabel("Survival Rate")
    axes[1, 0].set_ylim(0, 1)

    # 4 — Correlation heatmap of numerical features
    numerical = df.select_dtypes(include=["number"])
    corr = numerical.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=axes[1, 1],
        square=True,
    )
    axes[1, 1].set_title("Numerical Feature Correlation")

    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)
