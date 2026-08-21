import numpy as np
import pandas as pd


def previous_value(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """
    Previous-cycle value for each patient.
    """

    return (
        df.groupby("USUBJID")[column]
        .shift(1)
    )


def delta(
    current: pd.Series,
    previous: pd.Series,
) -> pd.Series:
    """
    Current value minus previous-cycle value.
    """

    return current - previous


def percent_change(
    current: pd.Series,
    previous: pd.Series,
) -> pd.Series:
    """
    Relative change from previous cycle.

    If previous value is zero, return NaN rather than
    creating an artificial denominator.
    """

    denominator = previous.replace(0, np.nan)

    return (current - previous) / denominator


def rolling_mean(
    df: pd.DataFrame,
    column: str,
    window: int = 3,
) -> pd.Series:
    """
    Rolling mean using PREVIOUS cycles only.
    """

    return (
        df.groupby("USUBJID")[column]
        .transform(
            lambda x: (
                x.rolling(
                    window=window,
                    min_periods=1,
                )
                .mean()
                .shift(1)
            )
        )
    )


def rolling_min(
    df: pd.DataFrame,
    column: str,
    window: int = 3,
) -> pd.Series:
    """
    Rolling minimum using PREVIOUS cycles only.
    """

    return (
        df.groupby("USUBJID")[column]
        .transform(
            lambda x: (
                x.rolling(
                    window=window,
                    min_periods=1,
                )
                .min()
                .shift(1)
            )
        )
    )


def rolling_max(
    df: pd.DataFrame,
    column: str,
    window: int = 3,
) -> pd.Series:
    """
    Rolling maximum using PREVIOUS cycles only.
    """

    return (
        df.groupby("USUBJID")[column]
        .transform(
            lambda x: (
                x.rolling(
                    window=window,
                    min_periods=1,
                )
                .max()
                .shift(1)
            )
        )
    )




