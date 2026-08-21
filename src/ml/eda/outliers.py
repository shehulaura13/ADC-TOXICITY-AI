import pandas as pd

from src.utils.config import EDA_TABLES

from src.ml.eda.eda_scope import (
    numeric_predictor_columns,
)


def outlier_report(
    df: pd.DataFrame,
):

    rows = []

    columns = numeric_predictor_columns(df)

    for col in columns:

        series = df[col].dropna()

        if series.empty:
            continue

        # ----------------------------------------------------
        # Don't calculate IQR outliers for binary variables
        # ----------------------------------------------------

        unique_values = series.nunique()

        if unique_values <= 2:

            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:

            lower = q1
            upper = q3

        else:

            lower = (
                q1 - 1.5 * iqr
            )

            upper = (
                q3 + 1.5 * iqr
            )

        lower_count = int(
            (series < lower).sum()
        )

        upper_count = int(
            (series > upper).sum()
        )

        rows.append({

            "Feature": col,

            "Q1": q1,

            "Q3": q3,

            "IQR": iqr,

            "Lower_Bound": lower,

            "Upper_Bound": upper,

            "Lower_Outliers":
                lower_count,

            "Upper_Outliers":
                upper_count,

            "Total_Outliers":
                lower_count
                + upper_count,

            "Outlier_Percent":
                round(
                    (
                        lower_count
                        + upper_count
                    )
                    / len(series)
                    * 100,
                    3,
                ),

        })

    report = pd.DataFrame(rows)

    if not report.empty:

        report = report.sort_values(
            "Outlier_Percent",
            ascending=False,
        )

    report.to_csv(
        EDA_TABLES
        / "outlier_report.csv",
        index=False,
    )

    print("\nOutlier Report")
    print("=" * 60)

    print(
        report.head(30)
        .to_string(index=False)
    )

    return report


