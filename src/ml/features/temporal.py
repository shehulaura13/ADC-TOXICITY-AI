import pandas as pd

from src.utils.constants import LONGITUDINAL_LABS

from src.ml.features.feature_utils import (
    previous_value,
    delta,
    percent_change,
    rolling_mean,
    rolling_min,
    rolling_max,
)


def build_temporal_features(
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
    # Previous-cycle values
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_PREV"] = previous_value(
            df,
            lab,
        )

    # ========================================================
    # Absolute changes
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_CHANGE"] = delta(
            df[lab],
            df[f"{lab}_PREV"],
        )

    # ========================================================
    # Percentage changes
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_PCT_CHANGE"] = percent_change(
            df[lab],
            df[f"{lab}_PREV"],
        )

    # ========================================================
    # Previous 3-cycle mean
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_MEAN_3"] = rolling_mean(
            df,
            lab,
            window=3,
        )

    # ========================================================
    # Previous 3-cycle minimum
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_MIN_3"] = rolling_min(
            df,
            lab,
            window=3,
        )

    # ========================================================
    # Previous 3-cycle maximum
    # ========================================================

    for lab in LONGITUDINAL_LABS:

        df[f"{lab}_MAX_3"] = rolling_max(
            df,
            lab,
            window=3,
        )

    return df



