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

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

PATIENT_COL = "USUBJID"
CYCLE_COL = "CYCLE"


# ============================================================
# BASIC TARGET AUDIT
# ============================================================

def audit_split(df: pd.DataFrame, split_name: str) -> None:

    print("\n" + "=" * 80)
    print(f"TARGET PREVALENCE AUDIT: {split_name}")
    print("=" * 80)

    n_rows = len(df)
    n_patients = df[PATIENT_COL].nunique()

    print(f"Rows:      {n_rows:,}")
    print(f"Patients:  {n_patients:,}")

    for target in TARGETS:

        if target not in df.columns:
            print(f"\nWARNING: {target} not found")
            continue

        print("\n" + "-" * 80)
        print(target)
        print("-" * 80)

        # ----------------------------------------------------
        # Row-level prevalence
        # ----------------------------------------------------

        positive_rows = df[target].fillna(0).astype(int).sum()

        row_prevalence = (
            positive_rows / n_rows
            if n_rows > 0
            else 0.0
        )

        print(f"Positive cycle rows : {positive_rows:,}")
        print(f"Row prevalence      : {row_prevalence:.4%}")

        # ----------------------------------------------------
        # Patient-level EVER positive
        # ----------------------------------------------------

        patient_target = (
            df.groupby(PATIENT_COL)[target]
            .max()
            .fillna(0)
            .astype(int)
        )

        positive_patients = patient_target.sum()

        patient_prevalence = (
            positive_patients / n_patients
            if n_patients > 0
            else 0.0
        )

        print(f"Positive patients   : {positive_patients:,}")
        print(f"Patient prevalence  : {patient_prevalence:.4%}")

        # ----------------------------------------------------
        # Number of events per patient
        # ----------------------------------------------------

        events_per_patient = (
            df.groupby(PATIENT_COL)[target]
            .sum()
        )

        print(
            f"Mean positive cycles/patient : "
            f"{events_per_patient.mean():.3f}"
        )

        print(
            f"Patients with >=1 event      : "
            f"{(events_per_patient > 0).sum():,}"
        )

        print(
            f"Patients with >1 event       : "
            f"{(events_per_patient > 1).sum():,}"
        )

        # ----------------------------------------------------
        # Distribution by cycle
        # ----------------------------------------------------

        if CYCLE_COL in df.columns:

            by_cycle = (
                df.groupby(CYCLE_COL)[target]
                .agg(
                    rows="size",
                    events="sum",
                )
                .reset_index()
            )

            by_cycle["prevalence"] = (
                by_cycle["events"]
                / by_cycle["rows"]
            )

            print("\nEvents by cycle:")

            print(
                by_cycle.to_string(
                    index=False,
                    formatters={
                        "prevalence": "{:.3%}".format
                    },
                )
            )


# ============================================================
# COMPARE CUMULATIVE / PREVIOUS / NEXT LABELS
# ============================================================

def audit_related_targets(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    print("\n" + "=" * 80)
    print(f"RELATED TARGET AUDIT: {split_name}")
    print("=" * 80)

    possible_targets = [
        "ANY_G3",
        "ANC_G3",
        "PLT_G3",
        "LIVER_G3",

        "PREV_ANY_G3",
        "PREV_ANC_G3",
        "PREV_PLT_G3",
        "PREV_LIVER_G3",

        "NEXT_ANY_G3",
        "NEXT_ANC_G3",
        "NEXT_PLT_G3",
        "NEXT_LIVER_G3",
    ]

    existing = [
        col
        for col in possible_targets
        if col in df.columns
    ]

    if not existing:
        print("No related target columns found.")
        return

    for col in existing:

        values = (
            df[col]
            .fillna(0)
            .astype(int)
        )

        print(
            f"{col:20s}"
            f" rows_positive={values.sum():6,d}"
            f" prevalence={values.mean():8.3%}"
        )


# ============================================================
# NEXT-EVENT CONSISTENCY CHECK
# ============================================================

def check_next_event_logic(
    df: pd.DataFrame,
    split_name: str,
) -> None:

    print("\n" + "=" * 80)
    print(f"NEXT-EVENT LOGIC CHECK: {split_name}")
    print("=" * 80)

    if "NEXT_ANY_G3" not in df.columns:
        print("NEXT_ANY_G3 not found.")
        return

    if "ANY_G3" not in df.columns:
        print("ANY_G3 not found; cannot compare.")
        return

    # --------------------------------------------------------
    # Does NEXT_ANY_G3 correspond to a future event?
    # --------------------------------------------------------

    next_positive = (
        df["NEXT_ANY_G3"]
        .fillna(0)
        .astype(int)
        == 1
    )

    current_positive = (
        df["ANY_G3"]
        .fillna(0)
        .astype(int)
        == 1
    )

    print(
        "NEXT_ANY_G3 positive rows:",
        next_positive.sum(),
    )

    print(
        "ANY_G3 positive rows:",
        current_positive.sum(),
    )

    # --------------------------------------------------------
    # Important:
    #
    # We want to know whether NEXT_ANY_G3 is predicting
    # a subsequent event rather than simply reproducing
    # the current-cycle event.
    # --------------------------------------------------------

    if CYCLE_COL in df.columns:

        print("\nCycle-level NEXT_ANY_G3 events:")

        result = (
            df.loc[next_positive]
            .groupby(CYCLE_COL)
            .size()
            .rename("NEXT_ANY_G3_events")
        )

        print(result.to_string())


# ============================================================
# MAIN
# ============================================================

def main():

    for split_name, path in SPLITS.items():

        print("\n")
        print("=" * 80)
        print(f"LOADING {split_name}")
        print(path)
        print("=" * 80)

        if not path.exists():

            print(
                f"WARNING: file not found: {path}"
            )

            continue

        df = pd.read_csv(path)

        audit_split(
            df,
            split_name,
        )

        audit_related_targets(
            df,
            split_name,
        )

        check_next_event_logic(
            df,
            split_name,
        )


if __name__ == "__main__":
    main()

