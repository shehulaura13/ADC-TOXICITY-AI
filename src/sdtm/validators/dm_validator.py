"""
SDTM Validation

Purpose
-------
Validate SDTM domains before they are saved.

Current domains
---------------
- DM
"""

from __future__ import annotations

import pandas as pd


def validate_dm(dm: pd.DataFrame) -> None:
    """
    Validate the SDTM Demographics (DM) domain.
    Raises ValueError if validation fails.
    """

    print("\n==============================")
    print("Validating SDTM DM...")
    print("==============================")

    # --------------------------------------------------
    # Required columns
    # --------------------------------------------------

    required_columns = [
        "STUDYID",
        "DOMAIN",
        "USUBJID",
        "SUBJID",
        "SITEID",
        "AGE",
        "AGEU",
        "SEX",
        "RACE",
        "RFSTDTC",
        "RFENDTC",
    ]

    missing_columns = [
        c for c in required_columns
        if c not in dm.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("✓ Required columns present")

    # --------------------------------------------------
    # Unique patients
    # --------------------------------------------------

    if dm["USUBJID"].duplicated().any():
        raise ValueError(
            "Duplicate USUBJID found."
        )

    print("✓ USUBJID unique")

    # --------------------------------------------------
    # Required values
    # --------------------------------------------------

    required_values = [
        "USUBJID",
        "AGE",
        "SEX",
        "RACE",
    ]

    if dm[required_values].isnull().any().any():
        raise ValueError(
            "Missing required values."
        )

    print("✓ Required values present")

    # --------------------------------------------------
    # Age
    # --------------------------------------------------

    if (dm["AGE"] < 18).any():
        raise ValueError(
            "AGE below 18 detected."
        )

    print("✓ AGE valid")

    # --------------------------------------------------
    # Sex
    # --------------------------------------------------

    valid_sex = {"M", "F"}

    invalid = set(dm["SEX"]) - valid_sex

    if invalid:
        raise ValueError(
            f"Invalid SEX values: {invalid}"
        )

    print("✓ SEX valid")

    # --------------------------------------------------
    # Dates
    # --------------------------------------------------

    start = pd.to_datetime(dm["RFSTDTC"])
    end = pd.to_datetime(dm["RFENDTC"])

    if (start > end).any():
        raise ValueError(
            "RFSTDTC occurs after RFENDTC."
        )

    print("✓ Study dates valid")

    print("\n✅ DM validation passed.\n")
