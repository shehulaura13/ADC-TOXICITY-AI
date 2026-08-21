import pandas as pd


IMPUTED_COLUMNS = [
    "ALT",
    "AST",
    "ALB",
    "ALP",
    "BILI",
    "ANC",
    "PLAT",
    "LVEF",
    "ECOG",
]


def validate_imputation(
    df: pd.DataFrame,
):

    missing_columns = [
        col
        for col in IMPUTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing expected imputed columns: "
            f"{missing_columns}"
        )

    remaining_missing = (
        df[IMPUTED_COLUMNS]
        .isna()
        .sum()
    )

    remaining_missing = (
        remaining_missing[
            remaining_missing > 0
        ]
    )

    if not remaining_missing.empty:

        raise ValueError(
            "Imputation incomplete. "
            "Remaining missing values:\n"
            f"{remaining_missing}"
        )

    print(
        "Imputation validation passed."
    )

