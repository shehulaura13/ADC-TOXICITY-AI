"""Validate the already-defined modeling population.

Eligibility is defined upstream in targets/target.py.
This module exists temporarily to preserve existing imports.
"""

import pandas as pd

from src.utils.constants import PREDICTION_TARGET_COLUMNS


def get_modeling_population(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and return the existing target-eligible population."""

    required = {
        "USUBJID",
        "CYCLE",
        "TARGET_CYCLE",
        *PREDICTION_TARGET_COLUMNS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Modeling population missing: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Modeling population is empty.")

    if df[["USUBJID", "CYCLE", "TARGET_CYCLE"]].isna().any().any():
        raise ValueError("Missing patient or cycle identifiers.")

    if df.duplicated(["USUBJID", "CYCLE"]).any():
        raise ValueError("Duplicate patient-cycle observations.")

    if not df["TARGET_CYCLE"].eq(df["CYCLE"] + 1).all():
        raise ValueError("Incorrect target-cycle alignment.")

    for target in PREDICTION_TARGET_COLUMNS:
        if not df[target].isin([0, 1]).all():
            raise ValueError(f"Invalid or missing target: {target}")

    return df.copy()


