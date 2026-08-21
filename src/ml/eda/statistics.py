import pandas as pd

from src.utils.config import EDA_TABLES

from src.ml.eda.eda_scope import (
    numeric_predictor_columns,
)


def descriptive_statistics(
    df: pd.DataFrame,
):

    columns = numeric_predictor_columns(df)

    summary = (
        df[columns]
        .describe()
        .T
        .round(3)
    )

    print("\nNumeric Predictor Statistics")
    print("=" * 60)

    print(
        summary.head(30).to_string()
    )

    summary.to_csv(
        EDA_TABLES
        / "descriptive_statistics.csv"
    )

    return summary


