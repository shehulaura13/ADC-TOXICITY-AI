import pandas as pd

from src.utils.constants import PREDICTION_TARGET_COLUMNS


def validate_features(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
) -> None:

    print("=" * 60)
    print(
        f"Validating {dataset_name} features..."
    )

    # ========================================================
    # Required identifiers
    # ========================================================

    required_ids = [
        "USUBJID",
        "CYCLE",
    ]

    for col in required_ids:

        if col not in df.columns:

            raise ValueError(
                f"{dataset_name}: missing {col}."
            )

        if df[col].isna().any():

            raise ValueError(
                f"{dataset_name}: missing {col} values."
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
            f"{dataset_name}: "
            f"{duplicates} duplicate patient-cycle rows."
        )

    # ========================================================
    # Clinical ranges
    # ========================================================

    positive_columns = [
        "ALT",
        "AST",
        "ALP",
        "ALB",
        "BILI",
        "ANC",
        "PLAT",
    ]

    for col in positive_columns:

        if col not in df.columns:
            continue

        invalid = (
            df[col].dropna() < 0
        ).any()

        if invalid:

            raise ValueError(
                f"{dataset_name}: "
                f"{col} contains negative values."
            )

    # ========================================================
    # LVEF
    # ========================================================

    if "LVEF" in df.columns:

        invalid = (
            (df["LVEF"] < 0)
            |
            (df["LVEF"] > 100)
        )

        if invalid.any():

            raise ValueError(
                f"{dataset_name}: "
                "invalid LVEF values."
            )

    # ========================================================
    # Targets
    # ========================================================

    for target in PREDICTION_TARGET_COLUMNS:

        if target not in df.columns:

            raise ValueError(
                f"{dataset_name}: "
                f"missing target {target}."
            )

        values = set(
            df[target]
            .dropna()
            .unique()
        )

        if not values.issubset({0, 1}):

            raise ValueError(
                f"{dataset_name}: "
                f"{target} is not binary."
            )

    # ========================================================
    # No missing targets
    # ========================================================

    missing_targets = (
        df[PREDICTION_TARGET_COLUMNS]
        .isna()
        .sum()
        .sum()
    )

    if missing_targets > 0:

        raise ValueError(
            f"{dataset_name}: "
            "missing target values."
        )

    print(
        f"✓ {dataset_name} feature validation passed."
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )
