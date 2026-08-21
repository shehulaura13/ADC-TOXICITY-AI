import pandas as pd


PATIENT_COLUMN = "USUBJID"
CYCLE_COLUMN = "CYCLE"


def add_next_cycle_indicator(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Mark whether the immediate next clinical cycle exists.

    A row is eligible for next-cycle prediction only when
    cycle N+1 is actually observed for the same patient.
    """

    df = df.copy()

    required = {
        PATIENT_COLUMN,
        CYCLE_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = (
        df.sort_values(
            [PATIENT_COLUMN, CYCLE_COLUMN]
        )
        .reset_index(drop=True)
    )

    next_cycle = (
        df.groupby(PATIENT_COLUMN)[CYCLE_COLUMN]
        .shift(-1)
    )

    df["HAS_NEXT_CYCLE"] = (
        next_cycle
        == df[CYCLE_COLUMN] + 1
    ).astype(int)

    return df


def get_modeling_population(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return only patient-cycle rows for which the next cycle
    is actually observed.
    """

    df = add_next_cycle_indicator(df)

    modeling_df = (
        df.loc[
            df["HAS_NEXT_CYCLE"] == 1
        ]
        .copy()
        .reset_index(drop=True)
    )

    if modeling_df.empty:
        raise ValueError(
            "No eligible next-cycle observations found."
        )

    return modeling_df

