from __future__ import annotations

import pandas as pd


# ============================================================
# EXPECTED TARGETS
# ============================================================

TARGET_COLUMNS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


# ============================================================
# VALIDATE ONE FINAL DATASET
# ============================================================

def validate_final_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    print("=" * 70)
    print(
        f"VALIDATING FINAL DATASET: {dataset_name}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Empty dataset
    # --------------------------------------------------------

    if df.empty:
        raise ValueError(
            f"{dataset_name}: dataset is empty."
        )

    # --------------------------------------------------------
    # Required ID
    # --------------------------------------------------------

    if "USUBJID" not in df.columns:
        raise ValueError(
            f"{dataset_name}: USUBJID missing."
        )

    # --------------------------------------------------------
    # Required cycle
    # --------------------------------------------------------

    if "CYCLE" not in df.columns:
        raise ValueError(
            f"{dataset_name}: CYCLE missing."
        )

    # --------------------------------------------------------
    # Cycle 0 must exist
    # --------------------------------------------------------

    if df["CYCLE"].min() != 0:
        raise ValueError(
            f"{dataset_name}: cycle 0 baseline missing."
        )

    # --------------------------------------------------------
    # Cycle must be non-negative
    # --------------------------------------------------------

    if (df["CYCLE"] < 0).any():
        raise ValueError(
            f"{dataset_name}: negative cycle detected."
        )

    # --------------------------------------------------------
    # Duplicate patient-cycle combinations
    # --------------------------------------------------------

    duplicates = df.duplicated(
        subset=["USUBJID", "CYCLE"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"{dataset_name}: "
            f"{duplicates} duplicate patient-cycle rows."
        )

    # --------------------------------------------------------
    # Target presence
    # --------------------------------------------------------

    missing_targets = [
        col
        for col in TARGET_COLUMNS
        if col not in df.columns
    ]

    if missing_targets:
        raise ValueError(
            f"{dataset_name}: missing targets: "
            f"{missing_targets}"
        )

    # --------------------------------------------------------
    # Target values
    # --------------------------------------------------------

    for target in TARGET_COLUMNS:

        values = set(
            df[target]
            .dropna()
            .unique()
        )

        if not values.issubset({0, 1}):
            raise ValueError(
                f"{dataset_name}: "
                f"{target} contains values outside 0/1: "
                f"{values}"
            )

    # --------------------------------------------------------
    # Target missingness
    # --------------------------------------------------------

    for target in TARGET_COLUMNS:

        missing = df[target].isna().sum()

        if missing > 0:
            print(
                f"WARNING: {target} has "
                f"{missing} missing values."
            )

    # --------------------------------------------------------
    # Infinite values
    # --------------------------------------------------------

    numeric = df.select_dtypes(
        include="number"
    )

    infinite_count = (
        numeric
        .isin([float("inf"), float("-inf")])
        .sum()
        .sum()
    )

    if infinite_count > 0:
        raise ValueError(
            f"{dataset_name}: "
            f"{infinite_count} infinite values detected."
        )

    # --------------------------------------------------------
    # Constant columns
    # --------------------------------------------------------

    constant_columns = []

    for col in df.columns:

        if col in [
            "USUBJID",
            "CYCLE",
            *TARGET_COLUMNS,
        ]:
            continue

        if df[col].nunique(
            dropna=False
        ) <= 1:

            constant_columns.append(col)

    if constant_columns:

        print(
            "WARNING: constant columns detected:"
        )

        for col in constant_columns:
            print(
                f"  {col}"
            )

    # --------------------------------------------------------
    # Missingness report
    # --------------------------------------------------------

    missing = (
        df.isna()
        .sum()
        .sort_values(
            ascending=False
        )
    )

    missing = missing[
        missing > 0
    ]

    if len(missing) > 0:

        print()
        print(
            "Remaining missing values:"
        )

        for col, count in missing.items():

            pct = (
                count / len(df)
            ) * 100

            print(
                f"  {col:<35}"
                f"{count:>6} "
                f"({pct:6.2f}%)"
            )

    else:

        print(
            "No missing values detected."
        )

    print()
    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    print(
        f"Patients: {df['USUBJID'].nunique():,}"
    )

    print(
        "FINAL DATASET VALIDATION PASSED."
    )


# ============================================================
# VALIDATE SPLIT SCHEMA
# ============================================================

def validate_split_schema(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
) -> None:

    train_columns = set(train.columns)
    calibration_columns = set(
        calibration.columns
    )
    test_columns = set(
        test.columns
    )

    if not (
        train_columns
        == calibration_columns
        == test_columns
    ):

        raise ValueError(
            "Train/calibration/test "
            "schemas do not match."
        )

    print(
        "Train/calibration/test schemas match."
    )


def validate_structural_missingness(
    df: pd.DataFrame,
) -> None:

    change_columns = [
        "ALT_CHANGE",
        "AST_CHANGE",
        "ALB_CHANGE",
        "ALP_CHANGE",
        "BILI_CHANGE",
        "ANC_CHANGE",
        "PLAT_CHANGE",
        "LVEF_CHANGE",
        "ALT_PCT_CHANGE",
        "AST_PCT_CHANGE",
        "ALB_PCT_CHANGE",
        "ALP_PCT_CHANGE",
        "BILI_PCT_CHANGE",
        "ANC_PCT_CHANGE",
        "PLAT_PCT_CHANGE",
        "LVEF_PCT_CHANGE",
    ]

    for col in change_columns:

        if col not in df.columns:
            continue

        missing_mask = df[col].isna()

        if not missing_mask.any():
            continue

        invalid = df.loc[
            missing_mask
            & (df["CYCLE"] != 0)
        ]

        if not invalid.empty:

            raise ValueError(
                f"{col}: missing values found "
                "outside CYCLE 0."
            )

        print(
            f"{col}: "
            f"{int(missing_mask.sum())} "
            "structural baseline NaNs."
        )




# ============================================================
# COMPLETE VALIDATION
# ============================================================



    

def validate_all(
        train: pd.DataFrame,
        calibration: pd.DataFrame,
        test: pd.DataFrame,
    ) -> None:

        validate_final_dataset(
            train,
            "TRAIN",
        )

        validate_final_dataset(
            calibration,
            "CALIBRATION",
        )

        validate_final_dataset(
            test,
            "TEST",
        )

        validate_split_schema(
            train,
            calibration,
            test,
        )

        validate_structural_missingness(
            train,
        

        )

        validate_structural_missingness(
            calibration,
          

        )

        validate_structural_missingness(
            test,
           

        )






if __name__ == "__main__":

    import pandas as pd

    from src.utils.config import ML_DATA

    print("=" * 70)
    print("FINAL FEATURE SELECTION VALIDATION")
    print("=" * 70)

    train = pd.read_csv(
        ML_DATA / "train_final.csv"
    )

    calibration = pd.read_csv(
        ML_DATA / "calibration_final.csv"
    )

    test = pd.read_csv(
        ML_DATA / "test_final.csv"
    )

    print(
        f"TRAIN loaded       : {train.shape}"
    )

    print(
        f"CALIBRATION loaded : {calibration.shape}"
    )

    print(
        f"TEST loaded        : {test.shape}"
    )

    validate_all(
        train,
        calibration,
        test,
    )


