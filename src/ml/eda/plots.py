import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import EDA_FIGURES

from src.ml.eda.eda_scope import (
    TARGET_COLUMNS,
)


CLINICAL_PLOT_COLUMNS = [
    "AGE",
    "BMI",
    "ALT",
    "AST",
    "ALP",
    "BILI",
    "ALB",
    "ANC",
    "PLAT",
    "LVEF",
    "EXDOSEKG",
    "CUM_DOSE",
    "DOSE_INTENSITY",
]


def _available(
    df: pd.DataFrame,
    columns,
):
    return [
        col
        for col in columns
        if col in df.columns
    ]


def correlation_heatmap(
    df: pd.DataFrame,
):

    columns = _available(
        df,
        CLINICAL_PLOT_COLUMNS,
    )

    if len(columns) < 2:
        return None

    corr = (
        df[columns]
        .corr(numeric_only=True)
    )

    plt.figure(
        figsize=(11, 9)
    )

    plt.imshow(
        corr,
        aspect="auto",
    )

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90,
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns,
    )

    plt.title(
        "Clinical / Exposure Feature Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        EDA_FIGURES
        / "correlation_heatmap.png",
        dpi=300,
    )

    plt.close()

    corr.to_csv(
        EDA_FIGURES
        / "clinical_feature_correlations.csv"
    )

    return corr


def plot_distributions(
    df: pd.DataFrame,
):

    columns = _available(
        df,
        CLINICAL_PLOT_COLUMNS,
    )

    for col in columns:

        plt.figure(
            figsize=(6, 4)
        )

        plt.hist(
            df[col].dropna(),
            bins=30,
        )

        plt.title(
            f"{col} Distribution"
        )

        plt.xlabel(col)
        plt.ylabel("Count")

        plt.tight_layout()

        plt.savefig(
            EDA_FIGURES
            / f"{col}_distribution.png",
            dpi=300,
        )

        plt.close()


def boxplots_by_target(
    df: pd.DataFrame,
):

    columns = _available(
        df,
        [
            "ALB",
            "ANC",
            "PLAT",
            "ALT",
            "AST",
            "BILI",
            "LVEF",
            "CUM_DOSE",
            "EXDOSEKG",
            "DOSE_INTENSITY",
        ],
    )

    # --------------------------------------------------------
    # Only make the clinically useful primary target plots
    # --------------------------------------------------------

    target = "NEXT_ANY_G3"

    if target not in df.columns:
        return

    for feature in columns:

        group0 = (
            df.loc[
                df[target] == 0,
                feature,
            ]
            .dropna()
        )

        group1 = (
            df.loc[
                df[target] == 1,
                feature,
            ]
            .dropna()
        )

        if group0.empty or group1.empty:
            continue

        plt.figure(
            figsize=(6, 4)
        )

        plt.boxplot(
            [
                group0,
                group1,
            ],
            tick_labels=[
                "No G3+",
                "Next-cycle G3+",
            ],
        )

        plt.title(
            f"{feature} vs {target}"
        )

        plt.ylabel(feature)

        plt.tight_layout()

        plt.savefig(
            EDA_FIGURES
            / f"{feature}_{target}_boxplot.png",
            dpi=300,
        )

        plt.close()


def target_prevalence_plot(
    df: pd.DataFrame,
):

    available_targets = [
        target
        for target in TARGET_COLUMNS
        if target in df.columns
    ]

    if not available_targets:
        return

    prevalence = (
        df[available_targets]
        .mean()
        .mul(100)
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        prevalence.index,
        prevalence.values,
    )

    plt.ylabel(
        "Positive rate (%)"
    )

    plt.title(
        "Next-Cycle Grade 3+ Toxicity Prevalence"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        EDA_FIGURES
        / "target_prevalence.png",
        dpi=300,
    )

    plt.close()




       




