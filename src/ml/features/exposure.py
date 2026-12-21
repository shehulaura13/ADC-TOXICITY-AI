import numpy as np
import pandas as pd


def build_exposure_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = (
        df
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
        .copy()
    )

    required = {
        "USUBJID",
        "CYCLE",
        "EXDOSEKG",
        "DOSE_DELAY",
    }

    missing = required - set(
        result.columns
    )

    if missing:
        raise ValueError(
            "Exposure features missing "
            f"columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Cumulative administered dose through current cycle
    #
    # Valid because the prediction time is AFTER the
    # current-cycle treatment decision.
    # --------------------------------------------------------

    result["CUM_DOSE"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["EXDOSEKG"]
        .cumsum()
    )

    # --------------------------------------------------------
    # Previous administered dose
    # --------------------------------------------------------

    result["PREV_DOSE"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["EXDOSEKG"]
        .shift(1)
        .fillna(0.0)
    )

    # --------------------------------------------------------
    # Current vs previous dose
    # --------------------------------------------------------

    result["DOSE_CHANGE"] = (
        result["EXDOSEKG"]
        - result["PREV_DOSE"]
    )

    denominator = (
        result["PREV_DOSE"]
        .replace(0, np.nan)
    )

    result["DOSE_PCT_CHANGE"] = (
        result["DOSE_CHANGE"]
        / denominator
    )

    # --------------------------------------------------------
    # Previous delay
    # --------------------------------------------------------

    result["PREV_DELAY"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["DOSE_DELAY"]
        .shift(1)
        .fillna(0)
        .astype("int8")
    )

    # --------------------------------------------------------
    # Number of delays observed through current cycle
    # --------------------------------------------------------

    result["N_DELAYS"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["DOSE_DELAY"]
        .cumsum()
        .astype(int)
    )

    return result





