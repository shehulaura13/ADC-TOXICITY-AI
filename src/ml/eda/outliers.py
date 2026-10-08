"""Descriptive outlier screening for TRAIN data.

An IQR flag is not evidence of erroneous clinical data.
Discrete or zero-IQR variables are not assessed with this rule.
"""

import pandas as pd

from src.utils.config import EDA_TABLES
from src.ml.eda.eda_scope import numeric_predictor_columns


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for column in numeric_predictor_columns(df):

        series = df[column].dropna()

        if series.empty:
            continue

        if series.nunique() <= 10:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        # Zero IQR makes conventional Tukey fences
        # uninformative for this distribution.
        if iqr <= 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        n_lower = int((series < lower).sum())
        n_upper = int((series > upper).sum())

        rows.append({
            "Feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower_Bound": lower,
            "Upper_Bound": upper,
            "Lower_Outliers": n_lower,
            "Upper_Outliers": n_upper,
            "Total_Outliers": n_lower + n_upper,
            "Outlier_Percent": (
                100 * (n_lower + n_upper) / len(series)
            ),
        })

    columns = [
        "Feature", "Q1", "Q3", "IQR",
        "Lower_Bound", "Upper_Bound",
        "Lower_Outliers", "Upper_Outliers",
        "Total_Outliers", "Outlier_Percent",
    ]

    report = pd.DataFrame(rows, columns=columns)

    if not report.empty:
        report = report.sort_values(
            "Outlier_Percent",
            ascending=False,
        )

    EDA_TABLES.mkdir(parents=True, exist_ok=True)

    report.to_csv(
        EDA_TABLES / "outlier_report.csv",
        index=False,
    )

    print("\nDescriptive outlier screening")
    print("No observations are removed.")

    if not report.empty:
        print(report.head(20).to_string(index=False))

    return report





