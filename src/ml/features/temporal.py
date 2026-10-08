import pandas as pd

from src.ml.features.feature_utils import (
    delta,
    percent_change,
    previous_value,
    rolling_max,
    rolling_mean,
    rolling_min,
)

from src.utils.constants import (
    LONGITUDINAL_LABS,
)


def build_temporal_features(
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

    baseline = (
        result["CYCLE"] == 0
    )

    result["HAS_PREVIOUS_CYCLE"] = (
        result["CYCLE"] > 0
    ).astype("int8")

    for lab in LONGITUDINAL_LABS:

        previous_col = (
            f"{lab}_PREV"
        )

        change_col = (
            f"{lab}_CHANGE"
        )

        pct_change_col = (
            f"{lab}_PCT_CHANGE"
        )

        # ----------------------------------------------------
        # Previous cycle
        # ----------------------------------------------------

        result[previous_col] = (
            previous_value(
                result,
                lab,
            )
        )

        # Baseline has no previous cycle.
        # For the previous-value representation,
        # baseline is anchored to its current measurement.
        result.loc[
            baseline,
            previous_col,
        ] = result.loc[
            baseline,
            lab,
        ]

        # ----------------------------------------------------
        # Change
        # ----------------------------------------------------

        result[change_col] = delta(
            result[lab],
            result[previous_col],
        )

        result.loc[
            baseline,
            change_col,
        ] = 0.0

        # ----------------------------------------------------
        # Relative change
        # ----------------------------------------------------

        result[pct_change_col] = (
            percent_change(
                result[lab],
                result[previous_col],
            )
        )

        result.loc[
            baseline,
            pct_change_col,
        ] = 0.0

        # ----------------------------------------------------
        # Historical windows
        #
        # These use PREVIOUS cycles only.
        # ----------------------------------------------------

        result[
            f"{lab}_MEAN_3"
        ] = rolling_mean(
            result,
            lab,
            window=3,
        )

        result[
            f"{lab}_MIN_3"
        ] = rolling_min(
            result,
            lab,
            window=3,
        )

        result[
            f"{lab}_MAX_3"
        ] = rolling_max(
            result,
            lab,
            window=3,
        )

    return result





