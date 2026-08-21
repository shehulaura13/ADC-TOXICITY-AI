from __future__ import annotations

import pandas as pd

from src.utils.config import ML_DATA


# ============================================================
# V1 TARGETS
# ============================================================

TARGET_COLUMNS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


# ============================================================
# COLUMNS REMOVED FROM MODEL DATASET
#
# IMPORTANT:
# TARGETS ARE NOT HERE.
# They remain in train_final.csv / calibration_final.csv /
# test_final.csv and are separated later into X and y.
# ============================================================

DROP_COLUMNS = {

    # --------------------------------------------------------
    # Administrative
    # --------------------------------------------------------

    "DSDECOD",
    "DSTERM",
    "DISCONTINUE",
    "COMPLETED",

    # --------------------------------------------------------
    # Current-cycle toxicity
    # --------------------------------------------------------

    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",

    # --------------------------------------------------------
    # Unsupported V2 endpoints
    # --------------------------------------------------------

    "CARDIAC_G3",
    "OTHER_G3",

    "NEXT_CARDIAC_G3",
    "NEXT_OTHER_G3",

    "PREV_CARDIAC_G3",
    "PREV_OTHER_G3",

    "CONSEC_CARDIAC_G3",
    "CONSEC_OTHER_G3",

    "N_CARDIAC_G3",
    "N_OTHER_G3",

    "CARDIAC_G3_LAST3",
    "OTHER_G3_LAST3",

    "TIME_SINCE_CARDIAC_G3",
    "TIME_SINCE_OTHER_G3",

    # --------------------------------------------------------
    # Imaging / progression variables
    #
    # V1 does not use these as predictors.
    # --------------------------------------------------------

    "PD_FLAG",
    "ORR_FLAG",
    "RECIST_RESPONSE",
    "RECIST_RESPONSE_STD",
    "PCT_CHANGE_FROM_BASELINE",

}


# ============================================================
# FUTURE-TREATMENT VARIABLES
#
# These are not appropriate as predictors if they describe
# the treatment decision AFTER the prediction point.
#
# IMPORTANT:
# Current-cycle EXDOSE / EXDOSEKG are NOT removed.
# They describe treatment actually received in the current
# cycle and can be used to predict the next-cycle outcome.
# ============================================================

FUTURE_TREATMENT_COLUMNS = {

    "NEXT_DOSE",
    "NEXT_EXDOSE",
    "NEXT_EXDOSEKG",
    "NEXT_DOSE_CHANGE",
    "NEXT_DOSE_PCT_CHANGE",
    "NEXT_DOSE_DELAY",
    "NEXT_EXDELAY",
    "NEXT_EXREDUCE",
    "NEXT_EXDISC",

}


def get_existing(
    columns: set[str],
    df: pd.DataFrame,
) -> set[str]:

    return {
        col
        for col in columns
        if col in df.columns
    }


def select_features(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    df = df.copy()

    print("=" * 70)
    print(
        f"FEATURE SELECTION: {dataset_name}"
    )
    print("=" * 70)

    to_drop = (
        get_existing(
            DROP_COLUMNS,
            df,
        )
        |
        get_existing(
            FUTURE_TREATMENT_COLUMNS,
            df,
        )
    )

    # --------------------------------------------------------
    # NEVER drop the four V1 targets here.
    # --------------------------------------------------------

    to_drop -= set(TARGET_COLUMNS)

    print(
        f"Columns before selection: "
        f"{df.shape[1]}"
    )

    print(
        f"Columns being removed: "
        f"{len(to_drop)}"
    )

    for col in sorted(to_drop):
        print(
            f"  DROP: {col}"
        )

    selected = df.drop(
        columns=list(to_drop),
        errors="ignore",
    )

    # --------------------------------------------------------
    # Verify targets remain
    # --------------------------------------------------------

    missing_targets = [
        target
        for target in TARGET_COLUMNS
        if target not in selected.columns
    ]

    if missing_targets:

        raise ValueError(
            f"{dataset_name}: target columns "
            f"were lost during feature selection: "
            f"{missing_targets}"
        )

    # --------------------------------------------------------
    # Preserve cycle 0 baseline
    # --------------------------------------------------------

    if "CYCLE" not in selected.columns:

        raise ValueError(
            f"{dataset_name}: CYCLE missing."
        )

    print(
        f"Cycle range preserved: "
        f"{selected['CYCLE'].min()} -> "
        f"{selected['CYCLE'].max()}"
    )

    if selected["CYCLE"].min() != 0:

        raise ValueError(
            f"{dataset_name}: CYCLE 0 baseline "
            "is missing."
        )

    print(
        f"Columns after selection: "
        f"{selected.shape[1]}"
    )

    return selected


def build_final_datasets():

    print("=" * 70)
    print("FINAL FEATURE SELECTION PIPELINE")
    print("=" * 70)

    inputs = {
        "TRAIN": ML_DATA / "train_features.csv",
        "CALIBRATION": (
            ML_DATA / "calibration_features.csv"
        ),
        "TEST": ML_DATA / "test_features.csv",
    }

    outputs = {
        "TRAIN": ML_DATA / "train_final.csv",
        "CALIBRATION": (
            ML_DATA / "calibration_final.csv"
        ),
        "TEST": ML_DATA / "test_final.csv",
    }

    final = {}

    for name in [
        "TRAIN",
        "CALIBRATION",
        "TEST",
    ]:

        print()
        print(
            f"Loading {name}..."
        )

        df = pd.read_csv(
            inputs[name]
        )

        selected = select_features(
            df,
            dataset_name=name,
        )

        selected.to_csv(
            outputs[name],
            index=False,
        )

        print(
            f"Saved -> {outputs[name]}"
        )

        final[name] = selected

    print()
    print("=" * 70)
    print("FINAL FEATURE SELECTION COMPLETE")
    print("=" * 70)

    for name, df in final.items():

        print(
            f"{name:<12}: {df.shape}"
        )

    return final


if __name__ == "__main__":
    build_final_datasets()


