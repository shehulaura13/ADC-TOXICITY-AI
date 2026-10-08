import numpy as np
import pandas as pd

from src.utils.constants import (
    CURRENT_TOXICITY_COLUMNS,
    TIME_SINCE_NEVER_VALUE,
)


def _time_since_last_event(
    series: pd.Series,
) -> pd.Series:

    result = []

    last_event = None

    for position, value in enumerate(
        series
    ):

        if value == 1:

            last_event = position

            # Event occurred in the immediately
            # preceding history position.
            result.append(0)

        elif last_event is None:

            result.append(
                np.nan
            )

        else:

            result.append(
                position
                - last_event
            )

    return pd.Series(
        result,
        index=series.index,
        dtype=float,
    )


def _consecutive_events(
    series: pd.Series,
) -> pd.Series:

    streak = 0
    result = []

    for value in series:

        if value == 1:
            streak += 1

        else:
            streak = 0

        result.append(streak)

    return pd.Series(
        result,
        index=series.index,
    )


def build_toxicity_features(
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

    for column in (
        CURRENT_TOXICITY_COLUMNS
    ):

        previous = (
            result.groupby(
                "USUBJID",
                sort=False,
            )[column]
            .shift(1)
            .fillna(0)
            .astype(int)
        )

        result[
            f"PREV_{column}"
        ] = previous

        grouped = previous.groupby(
            result["USUBJID"],
            sort=False,
        )

        # ----------------------------------------------------
        # Has the event ever occurred previously?
        # ----------------------------------------------------

        result[
            f"EVER_HAD_{column}"
        ] = (
            grouped
            .cummax()
            .astype("int8")
        )

        # ----------------------------------------------------
        # Time since previous event
        # ----------------------------------------------------

        time_since = (
            grouped.transform(
                _time_since_last_event
            )
        )

        result[
            f"TIME_SINCE_{column}"
        ] = (
            time_since
            .fillna(
                TIME_SINCE_NEVER_VALUE
            )
        )

        # ----------------------------------------------------
        # Consecutive historical episodes
        # ----------------------------------------------------

        result[
            f"CONSEC_{column}"
        ] = (
            grouped.transform(
                _consecutive_events
            )
            .astype(int)
        )

        # ----------------------------------------------------
        # Historical event count
        # ----------------------------------------------------

        result[
            f"N_{column}"
        ] = (
            grouped
            .cumsum()
            .astype(int)
        )

        # ----------------------------------------------------
        # Events in previous three cycles
        # ----------------------------------------------------

        result[
            f"{column}_LAST3"
        ] = (
            grouped.transform(
                lambda values: (
                    values
                    .rolling(
                        window=3,
                        min_periods=1,
                    )
                    .sum()
                )
            )
            .astype(int)
        )

    # --------------------------------------------------------
    # Historical overall AE burden
    # --------------------------------------------------------

    result["PREV_MAX_CTCAE"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["MAX_CTCAE"]
        .shift(1)
        .fillna(0)
    )

    result["PREV_N_AE"] = (
        result.groupby(
            "USUBJID",
            sort=False,
        )["N_AE"]
        .shift(1)
        .fillna(0)
    )

    return result



