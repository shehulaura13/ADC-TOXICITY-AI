import pandas as pd

from src.utils.constants import STANDARD_DOSE


def build_exposure_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = (
        df.sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
        .copy()
    )

    # ========================================================
    # Cumulative exposure through current cycle
    # ========================================================

    df["CUM_DOSE"] = (
        df.groupby("USUBJID")["EXDOSEKG"]
        .cumsum()
    )

    # ========================================================
    # Previous cumulative exposure
    # ========================================================

    df["PREV_CUM_DOSE"] = (
        df.groupby("USUBJID")["CUM_DOSE"]
        .shift(1)
        .fillna(0)
    )

    # ========================================================
    # Current relative dose intensity
    # ========================================================

    df["DOSE_INTENSITY"] = (
        df["EXDOSEKG"] / STANDARD_DOSE
    )

    # ========================================================
    # Previous dose
    # ========================================================

    df["PREV_DOSE"] = (
        df.groupby("USUBJID")["EXDOSEKG"]
        .shift(1)
    )

    # First cycle has no previous dose.
    # Using current dose is a reasonable baseline.
    df["PREV_DOSE"] = (
        df["PREV_DOSE"]
        .fillna(df["EXDOSEKG"])
    )

    # ========================================================
    # Dose change
    # ========================================================

    df["DOSE_CHANGE"] = (
        df["EXDOSEKG"]
        - df["PREV_DOSE"]
    )

    df["DOSE_PCT_CHANGE"] = (
        df["DOSE_CHANGE"]
        /
        df["PREV_DOSE"].replace(
            0,
            pd.NA,
        )
    )

    # ========================================================
    # Previous delay
    # ========================================================

    df["PREV_DELAY"] = (
        df.groupby("USUBJID")["DOSE_DELAY"]
        .shift(1)
        .fillna(0)
    )

  

    # ========================================================
    # Number of previous/current delays
    # ========================================================

    df["N_DELAYS"] = (
        df.groupby("USUBJID")["DOSE_DELAY"]
        .cumsum()
    )

  

    # ========================================================
    # Full-dose indicator
    # ========================================================

    df["FULL_DOSE"] = (
        df["EXDOSEKG"] >= STANDARD_DOSE
    ).astype(int)

    return df




