import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu

from src.utils.config import EDA_TABLES

from src.ml.eda.eda_scope import (
    TARGET_COLUMNS,
    numeric_predictor_columns,
)


def _safe_mannwhitney(
    x0,
    x1,
):
    """
    Safely calculate Mann-Whitney U.
    """

    if len(x0) == 0 or len(x1) == 0:

        return np.nan

    if x0.nunique() <= 1 and x1.nunique() <= 1:

        if x0.iloc[0] == x1.iloc[0]:

            return 1.0

    try:

        _, pvalue = mannwhitneyu(
            x0,
            x1,
            alternative="two-sided",
        )

        return float(pvalue)

    except ValueError:

        return np.nan


def feature_target_statistics(
    df: pd.DataFrame,
):

    rows = []

    features = numeric_predictor_columns(df)

    for target in TARGET_COLUMNS:

        group0 = df[
            df[target] == 0
        ]

        group1 = df[
            df[target] == 1
        ]

        for feature in features:

            x0 = (
                group0[feature]
                .dropna()
            )

            x1 = (
                group1[feature]
                .dropna()
            )

            pvalue = _safe_mannwhitney(
                x0,
                x1,
            )

            median0 = (
                x0.median()
                if len(x0)
                else np.nan
            )

            median1 = (
                x1.median()
                if len(x1)
                else np.nan
            )

            mean0 = (
                x0.mean()
                if len(x0)
                else np.nan
            )

            mean1 = (
                x1.mean()
                if len(x1)
                else np.nan
            )

            rows.append({

                "Target": target,

                "Feature": feature,

                "N_No_Event": len(x0),

                "N_Event": len(x1),

                "Mean_No_Event": mean0,

                "Mean_Event": mean1,

                "Median_No_Event": median0,

                "Median_Event": median1,

                "Median_Difference":
                    median1 - median0
                    if pd.notna(
                        median0
                    )
                    and pd.notna(
                        median1
                    )
                    else np.nan,

                "P_Value": pvalue,

            })

    results = pd.DataFrame(rows)

    results = results.sort_values(
        [
            "Target",
            "P_Value",
        ],
        na_position="last",
    )

    results.to_csv(
        EDA_TABLES
        / "feature_target_statistics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # One file per target
    # --------------------------------------------------------

    for target in TARGET_COLUMNS:

        target_results = results[
            results["Target"] == target
        ]

        safe_name = target.lower()

        target_results.to_csv(
            EDA_TABLES
            / f"{safe_name}_feature_statistics.csv",
            index=False,
        )

    return results


