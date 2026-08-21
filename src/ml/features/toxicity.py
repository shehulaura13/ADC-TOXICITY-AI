import numpy as np
import pandas as pd

from src.utils.constants import CURRENT_TOXICITY_COLUMNS


def time_since_last_event(
    series: pd.Series,
) -> pd.Series:

    result = []

    last_event = None

    for i, value in enumerate(series):

        if value == 1:

            last_event = i
            result.append(0)

        elif last_event is None:

            result.append(np.nan)

        else:

            result.append(
                i - last_event
            )

    return pd.Series(
        result,
        index=series.index,
    )


def consecutive_events(
    series: pd.Series,
) -> pd.Series:

    streak = 0
    output = []

    for value in series:

        if value == 1:

            streak += 1

        else:

            streak = 0

        output.append(streak)

    return pd.Series(
        output,
        index=series.index,
    )


def build_toxicity_features(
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
    # Previous-cycle toxicity
    # ========================================================

    for col in CURRENT_TOXICITY_COLUMNS:

        df[f"PREV_{col}"] = (
            df.groupby("USUBJID")[col]
            .shift(1)
            .fillna(0)
            .astype(int)
        )

    # ========================================================
    # Historical toxicity
    # ========================================================

    for col in CURRENT_TOXICITY_COLUMNS:

        history = (
            df.groupby("USUBJID")[col]
            .shift(1)
            .fillna(0)
        )

        grouped = history.groupby(
            df["USUBJID"]
        )

        # ----------------------------------------------------
        # Time since previous toxicity
        # ----------------------------------------------------

        df[f"TIME_SINCE_{col}"] = (
            grouped.transform(
                time_since_last_event
            )
        )

        # ----------------------------------------------------
        # Consecutive toxicity episodes
        # ----------------------------------------------------

        df[f"CONSEC_{col}"] = (
            grouped.transform(
                consecutive_events
            )
        )

        # ----------------------------------------------------
        # Number of previous toxicity episodes
        # ----------------------------------------------------

        df[f"N_{col}"] = (
            grouped.cumsum()
            .astype(int)
        )

        # ----------------------------------------------------
        # Number of toxicity events in previous 3 cycles
        # ----------------------------------------------------

        df[f"{col}_LAST3"] = (
            grouped.transform(
                lambda x: (
                    x.rolling(
                        window=3,
                        min_periods=1,
                    )
                    .sum()
                )
            )
            .astype(int)
        )

    # ========================================================
    # Previous overall toxicity burden
    # ========================================================

    df["PREV_MAX_CTCAE"] = (
        df.groupby("USUBJID")["MAX_CTCAE"]
        .shift(1)
        .fillna(0)
    )

    df["PREV_N_AE"] = (
        df.groupby("USUBJID")["N_AE"]
        .shift(1)
        .fillna(0)
    )

    return df

