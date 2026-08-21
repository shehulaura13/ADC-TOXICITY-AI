from pathlib import Path

import pandas as pd


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/ml")

SPLITS = {
    "TRAIN": DATA_DIR / "train_final.csv",
    "CALIBRATION": DATA_DIR / "calibration_final.csv",
    "TEST": DATA_DIR / "test_final.csv",
}

PATIENT_COL = "USUBJID"
CYCLE_COL = "CYCLE"

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

PREV_TARGETS = {
    "NEXT_ANY_G3": "PREV_ANY_G3",
    "NEXT_ANC_G3": "PREV_ANC_G3",
    "NEXT_PLT_G3": "PREV_PLT_G3",
    "NEXT_LIVER_G3": "PREV_LIVER_G3",
}


# ============================================================
# PREPARE
# ============================================================

def prepare(df: pd.DataFrame) -> pd.DataFrame:

    required = {
        PATIENT_COL,
        CYCLE_COL,
        *TARGETS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.copy()

    df = df.sort_values(
        [PATIENT_COL, CYCLE_COL]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Determine whether a true next cycle exists.
    #
    # We require cycle N+1 to actually exist.
    # --------------------------------------------------------

    next_cycle = (
        df.groupby(PATIENT_COL)[CYCLE_COL]
        .shift(-1)
    )

    df["HAS_NEXT_CYCLE"] = (
        next_cycle == df[CYCLE_COL] + 1
    )

    return df


# ============================================================
# TERMINAL-CYCLE AUDIT
# ============================================================

def audit_terminal_cycles(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    print("\n" + "=" * 80)
    print(f"TERMINAL-CYCLE AUDIT: {split_name}")
    print("=" * 80)

    terminal = ~df["HAS_NEXT_CYCLE"]

    print(
        f"Rows without a true next cycle: "
        f"{terminal.sum():,}"
    )

    print(
        f"Rows with a true next cycle:    "
        f"{df['HAS_NEXT_CYCLE'].sum():,}"
    )

    print("\nTerminal rows by cycle:")

    print(
        df.loc[terminal, CYCLE_COL]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # A terminal row MUST NOT have a positive NEXT target.
    # --------------------------------------------------------

    for target in TARGETS:

        positive_terminal = (
            df.loc[terminal, target]
            .fillna(0)
            .astype(int)
            .sum()
        )

        print(
            f"{target:20s} "
            f"terminal positives = {positive_terminal}"
        )

        if positive_terminal > 0:

            raise ValueError(
                f"{split_name}: {target} has "
                f"{positive_terminal} positive values "
                f"on rows with no next cycle."
            )


# ============================================================
# TARGET ELIGIBILITY
# ============================================================

def audit_target_eligibility(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    print("\n" + "=" * 80)
    print(f"TARGET ELIGIBILITY AUDIT: {split_name}")
    print("=" * 80)

    eligible = df["HAS_NEXT_CYCLE"]

    print(
        f"Eligible modeling rows : {eligible.sum():,}"
    )

    print(
        f"Excluded terminal rows  : "
        f"{(~eligible).sum():,}"
    )

    for target in TARGETS:

        positives_all = (
            df[target]
            .fillna(0)
            .astype(int)
            .sum()
        )

        positives_eligible = (
            df.loc[eligible, target]
            .fillna(0)
            .astype(int)
            .sum()
        )

        print(
            f"\n{target}"
        )

        print(
            f"  positives - all rows      : "
            f"{positives_all:,}"
        )

        print(
            f"  positives - eligible rows : "
            f"{positives_eligible:,}"
        )


# ============================================================
# TEMPORAL PREV/NEXT CONSISTENCY
# ============================================================

def audit_temporal_consistency(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    print("\n" + "=" * 80)
    print(f"TEMPORAL CONSISTENCY AUDIT: {split_name}")
    print("=" * 80)

    # --------------------------------------------------------
    # We test:
    #
    # NEXT_G3 at cycle N
    #
    # against
    #
    # PREV_G3 at cycle N+2
    #
    # IF PREV_G3 means "G3 occurred in the immediately
    # previous cycle".
    #
    # This relationship should hold on continuous sequences.
    # --------------------------------------------------------

    continuous = df.copy()

    for target, prev_target in PREV_TARGETS.items():

        if prev_target not in continuous.columns:
            print(
                f"{prev_target}: not present; skipping."
            )
            continue

        future_prev = (
            continuous
            .groupby(PATIENT_COL)[prev_target]
            .shift(-2)
        )

        current_next = (
            continuous[target]
            .fillna(0)
            .astype(int)
        )

        comparable = (
            continuous["HAS_NEXT_CYCLE"]
            &
            future_prev.notna()
        )

        if comparable.sum() == 0:

            print(
                f"{target}: no comparable rows."
            )

            continue

        expected = (
            future_prev.loc[comparable]
            .fillna(0)
            .astype(int)
        )

        observed = current_next.loc[comparable]

        mismatches = (
            expected != observed
        ).sum()

        print(
            f"{target:20s} "
            f"comparable={comparable.sum():,} "
            f"mismatches={mismatches:,}"
        )

    print(
        "\nNOTE: A mismatch is only meaningful if "
        "PREV_*_G3 is explicitly defined as the "
        "immediately previous-cycle G3 indicator."
    )


# ============================================================
# BUILD MODELING POPULATION REPORT
# ============================================================

def report_modeling_population(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    eligible = df["HAS_NEXT_CYCLE"]

    print("\n" + "=" * 80)
    print(f"MODELING POPULATION: {split_name}")
    print("=" * 80)

    print(
        f"Original rows : {len(df):,}"
    )

    print(
        f"Eligible rows : {eligible.sum():,}"
    )

    print(
        f"Terminal rows : {(~eligible).sum():,}"
    )

    print(
        f"Patients      : "
        f"{df[PATIENT_COL].nunique():,}"
    )

    print("\nEligible rows by cycle:")

    print(
        df.loc[eligible, CYCLE_COL]
        .value_counts()
        .sort_index()
        .to_string()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    for split_name, path in SPLITS.items():

        print("\n\n")
        print("#" * 80)
        print(f"LOADING {split_name}")
        print(path)
        print("#" * 80)

        df = pd.read_csv(path)

        df = prepare(df)

        audit_terminal_cycles(
            df,
            split_name,
        )

        audit_target_eligibility(
            df,
            split_name,
        )

        audit_temporal_consistency(
            df,
            split_name,
        )

        report_modeling_population(
            df,
            split_name,
        )

    print("\n" + "=" * 80)
    print("TARGET VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

