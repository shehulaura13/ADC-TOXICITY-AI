import pandas as pd


CURRENT_TO_NEXT = {
    "ANY_G3": "NEXT_ANY_G3",
    "ANC_G3": "NEXT_ANC_G3",
    "PLT_G3": "NEXT_PLT_G3",
    "LIVER_G3": "NEXT_LIVER_G3",
}


def build_next_cycle_targets(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "USUBJID",
        "CYCLE",
        *CURRENT_TO_NEXT.keys(),
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing target columns: {missing}"
        )

    df = (
        df
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
        .copy()
    )

    # ---------------------------------------------------------
    # Create next-cycle outcomes
    # ---------------------------------------------------------

    for current_col, next_col in CURRENT_TO_NEXT.items():

        df[next_col] = (
            df
            .groupby("USUBJID")[current_col]
            .shift(-1)
        )

    # ---------------------------------------------------------
    # Check target construction
    # ---------------------------------------------------------

    for target in CURRENT_TO_NEXT.values():

        values = (
            df[target]
            .dropna()
            .unique()
        )

        if not set(values).issubset({0, 1}):

            raise ValueError(
                f"{target} contains "
                f"non-binary values: {values}"
            )

    return df


def remove_rows_without_next_cycle(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required_targets = [
        "NEXT_ANY_G3",
        "NEXT_ANC_G3",
        "NEXT_PLT_G3",
        "NEXT_LIVER_G3",
    ]

    before = len(df)

    df = df.dropna(
        subset=required_targets
    ).copy()

    after = len(df)

    print(
        f"Removed {before - after:,} rows "
        "without a complete next-cycle outcome."
    )

    return df


if __name__ == "__main__":

    from src.utils.config import ML_DATA

    df = pd.read_csv(
        ML_DATA / "observed_dataset.csv"
    )

    df = build_next_cycle_targets(df)

    print("\nTarget prevalence BEFORE filtering:")

    for target in [
        "NEXT_ANY_G3",
        "NEXT_ANC_G3",
        "NEXT_PLT_G3",
        "NEXT_LIVER_G3",
     
    ]:

        print(
            f"{target:20s}: "
            f"{df[target].mean():.3%}"
        )

    df = remove_rows_without_next_cycle(df)

    output = (
        ML_DATA /
        "observed_with_targets.csv"
    )

    df.to_csv(
        output,
        index=False,
    )

    print(
        f"\nSaved: {output}"
    )



