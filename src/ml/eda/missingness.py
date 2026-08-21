import pandas as pd

from src.utils.config import EDA_TABLES


def missingness_report(
    df: pd.DataFrame,
):

    report = (
        df.isna()
        .sum()
        .reset_index()
    )

    report.columns = [
        "Feature",
        "Missing",
    ]

    report["Percent"] = (
        report["Missing"]
        / len(df)
        * 100
    ).round(3)

    report = report.sort_values(
        "Missing",
        ascending=False,
    )

    print("\nMissing Values")
    print("=" * 60)

    print(
        report[
            report["Missing"] > 0
        ].head(30).to_string(index=False)
    )

    total_missing = int(
        report["Missing"].sum()
    )

    print(
        f"\nTotal missing cells: "
        f"{total_missing:,}"
    )

    report.to_csv(
        EDA_TABLES
        / "missing_values.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Post-imputation validation
    # --------------------------------------------------------

    remaining = report[
        report["Missing"] > 0
    ]

    if len(remaining) > 0:

        print(
            "\nWARNING:"
            " remaining missing values exist."
        )

    else:

        print(
            "No missing values remain."
        )

    return report


