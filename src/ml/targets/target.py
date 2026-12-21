import pandas as pd

from src.utils.config import ML_DATA

from src.utils.constants import (
    CURRENT_TO_NEXT_TARGET,
    PREDICTION_TARGET_COLUMNS,
)


# ============================================================
# BUILD NEXT-CYCLE TARGETS
# ============================================================

def build_next_cycle_targets(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "USUBJID",
        "CYCLE",
        "DISCONTINUE",
        *CURRENT_TO_NEXT_TARGET.keys(),
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Target construction is missing "
            f"columns: {sorted(missing)}"
        )

    result = (
        df
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
        .copy()
    )

    grouped = result.groupby(
        "USUBJID",
        sort=False,
    )

    # --------------------------------------------------------
    # Identify the actual next observed row
    # --------------------------------------------------------

    next_cycle = (
        grouped["CYCLE"]
        .shift(-1)
    )

    next_discontinue = (
        grouped["DISCONTINUE"]
        .shift(-1)
    )

    exact_next_cycle = (
        next_cycle
        == result["CYCLE"] + 1
    )

    # --------------------------------------------------------
    # Eligibility
    #
    # The next row must:
    #   1. exist,
    #   2. represent cycle t+1,
    #   3. not be only a terminal discontinuation row.
    # --------------------------------------------------------

    eligible = (
        exact_next_cycle
        & next_discontinue.eq(0)
    )

    result["TARGET_CYCLE"] = (
        next_cycle.where(eligible)
    )

    result["TARGET_ELIGIBLE"] = (
        eligible.astype("int8")
    )

    # --------------------------------------------------------
    # Create outcomes
    # --------------------------------------------------------

    for (
        current_column,
        target_column,
    ) in CURRENT_TO_NEXT_TARGET.items():

        next_value = (
            grouped[current_column]
            .shift(-1)
        )

        result[target_column] = (
            next_value.where(eligible)
        )

    return result


# ============================================================
# MODELING POPULATION
# ============================================================

def select_target_eligible_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if "TARGET_ELIGIBLE" not in df.columns:
        raise ValueError(
            "TARGET_ELIGIBLE has not been created."
        )

    result = (
        df.loc[
            df["TARGET_ELIGIBLE"] == 1
        ]
        .copy()
        .reset_index(drop=True)
    )

    if result.empty:
        raise ValueError(
            "No target-eligible rows were found."
        )

    return result


# ============================================================
# VALIDATION
# ============================================================

def _validate_targets(
    df: pd.DataFrame,
) -> None:

    required = {
        "USUBJID",
        "CYCLE",
        "TARGET_CYCLE",
        "TARGET_ELIGIBLE",
        *PREDICTION_TARGET_COLUMNS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Target dataset is missing columns: "
            f"{sorted(missing)}"
        )

    if df.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():
        raise ValueError(
            "Duplicate patient-cycle rows "
            "in target dataset."
        )

    if not (
        df["TARGET_CYCLE"]
        == df["CYCLE"] + 1
    ).all():
        raise ValueError(
            "TARGET_CYCLE is not exactly "
            "CYCLE + 1."
        )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        if df[target].isna().any():
            raise ValueError(
                f"{target} contains missing "
                "values in eligible rows."
            )

        values = set(
            df[target]
            .astype(int)
            .unique()
        )

        if not values.issubset(
            {0, 1}
        ):
            raise ValueError(
                f"{target} is not binary: "
                f"{sorted(values)}"
            )


# ============================================================
# PIPELINE
# ============================================================

def create_target_dataset() -> pd.DataFrame:

    print(
        "\n=== Next-cycle target construction ==="
    )

    input_path = (
        ML_DATA
        / "observed_dataset.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Observed dataset not found: "
            f"{input_path}"
        )

    df = pd.read_csv(
        input_path
    )

    df = build_next_cycle_targets(
        df
    )

    modeling_df = (
        select_target_eligible_rows(
            df
        )
    )

    _validate_targets(
        modeling_df
    )

    output_path = (
        ML_DATA
        / "observed_with_targets.csv"
    )

    modeling_df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Rows: {len(modeling_df):,}"
    )

    print(
        "Patients: "
        f"{modeling_df['USUBJID'].nunique():,}"
    )

    print(
        "Cycles: "
        f"{modeling_df['CYCLE'].min()}–"
        f"{modeling_df['CYCLE'].max()}"
    )

    print("\nTarget prevalence:")

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        print(
            f"  {target:20s} "
            f"{modeling_df[target].mean():.3%}"
        )

    print(
        f"\nSaved: {output_path}"
    )

    return modeling_df


if __name__ == "__main__":
    create_target_dataset()
