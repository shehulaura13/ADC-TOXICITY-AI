import pandas as pd


def validate_missingness(
    original: pd.DataFrame,
    observed: pd.DataFrame,
    report: pd.DataFrame,
    config: dict,
) -> None:

    print("Validating missingness...")

    # ========================================================
    # STRUCTURE
    # ========================================================

    if len(original) != len(observed):
        raise ValueError(
            "Row count changed during missingness injection."
        )

    if (
        original["USUBJID"].nunique()
        != observed["USUBJID"].nunique()
    ):
        raise ValueError(
            "Patient count changed."
        )

    if not original["USUBJID"].equals(
        observed["USUBJID"]
    ):
        raise ValueError(
            "USUBJID values/order changed."
        )

    if not original["CYCLE"].equals(
        observed["CYCLE"]
    ):
        raise ValueError(
            "CYCLE values/order changed."
        )

    # ========================================================
    # DUPLICATES
    # ========================================================

    if observed.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "Duplicate patient-cycle records detected."
        )

    # ========================================================
    # REPORT
    # ========================================================

    if report.empty:
        raise ValueError(
            "Missingness report is empty."
        )

    if report["Percent"].min() < 0:
        raise ValueError(
            "Negative missing percentage detected."
        )

    if report["Percent"].max() > 100:
        raise ValueError(
            "Missing percentage exceeds 100%."
        )

    # ========================================================
    # PROTECTED VARIABLES
    # ========================================================

    protected = [
        "USUBJID",
        "CYCLE",
    ]

    for column in protected:

        if observed[column].isna().any():

            raise ValueError(
                f"Protected column '{column}' "
                f"contains missing values."
            )

    # ========================================================
    # CONFIGURED VARIABLES EXIST
    # ========================================================

    for column in config:

        if column not in observed.columns:

            raise ValueError(
                f"Configured missingness column "
                f"'{column}' not found."
            )

    print(
        "Missingness validation passed."
    )

