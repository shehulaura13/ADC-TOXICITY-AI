import pandas as pd

from src.utils.config import (
    EDA_FIGURES,
    EDA_TABLES,
)

from src.ml.eda.eda_scope import (
    TARGET_COLUMNS,
)


REQUIRED_COLUMNS = [
    "USUBJID",
    "CYCLE",
] + TARGET_COLUMNS


def validate_eda(
    df: pd.DataFrame,
) -> None:
    """
    Validate the TRAIN feature dataset before EDA.

    This validation does not perform imputation, feature selection,
    or model training.
    """

    print("Running EDA validation...")

    # ========================================================
    # Required columns
    # ========================================================

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # ========================================================
    # Duplicate patient-cycle
    # ========================================================

    duplicates = df.duplicated(
        subset=[
            "USUBJID",
            "CYCLE",
        ]
    ).sum()

    if duplicates:
        raise ValueError(
            f"{duplicates} duplicate "
            f"patient-cycle rows found."
        )

    # ========================================================
    # Target validation
    # ========================================================

    for target in TARGET_COLUMNS:

        if df[target].isna().any():

            raise ValueError(
                f"Missing values in target: {target}"
            )

        values = set(
            df[target]
            .dropna()
            .unique()
        )

        if not values.issubset({0, 1}):

            raise ValueError(
                f"{target} is not binary. "
                f"Values found: {values}"
            )

    # ========================================================
    # Cycle validation
    # ========================================================

    print("\nCycle structure:")

    print(
        f"Minimum CYCLE: {df['CYCLE'].min()}"
    )

    print(
        f"Maximum CYCLE: {df['CYCLE'].max()}"
    )

    print(
        "\nCycle counts:"
    )

    print(
        df["CYCLE"]
        .value_counts()
        .sort_index()
        .head(15)
        .to_string()
    )

    # Negative cycles are invalid.
    if (df["CYCLE"] < 0).any():

        raise ValueError(
            "CYCLE contains negative values."
        )



    # ========================================================
    # Patient count
    # ========================================================

    patients = df["USUBJID"].nunique()

    if patients == 0:

        raise ValueError(
            "No patients found."
        )

    # ========================================================
    # Output directories
    # ========================================================

    EDA_TABLES.mkdir(
        parents=True,
        exist_ok=True,
    )

    EDA_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Patients: {patients:,}"
    )

    print("EDA validation PASSED.")


