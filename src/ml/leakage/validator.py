import pandas as pd

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


# ============================================================
# Expected structural columns
# ============================================================

REQUIRED_COLUMNS = [
    "USUBJID",
    "CYCLE",
]


# ============================================================
# Validate one dataset
# ============================================================

def validate_leakage_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    print(
        f"Validating leakage structure: "
        f"{dataset_name}..."
    )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{dataset_name}: missing required "
            f"columns: {missing}"
        )

    # --------------------------------------------------------
    # IDs cannot be missing
    # --------------------------------------------------------

    if df["USUBJID"].isna().any():

        raise ValueError(
            f"{dataset_name}: USUBJID contains "
            "missing values."
        )

    # --------------------------------------------------------
    # Cycle cannot be missing
    # --------------------------------------------------------

    if df["CYCLE"].isna().any():

        raise ValueError(
            f"{dataset_name}: CYCLE contains "
            "missing values."
        )

    # --------------------------------------------------------
    # Ordering
    # --------------------------------------------------------

    expected = (
        df.sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(drop=True)
    )

    actual = (
        df.reset_index(drop=True)
    )

    if not expected.equals(actual):

        raise ValueError(
            f"{dataset_name}: rows are not ordered "
            "by USUBJID and CYCLE."
        )

    # --------------------------------------------------------
    # Duplicate patient-cycle combinations
    # --------------------------------------------------------

    duplicates = df.duplicated(
        subset=[
            "USUBJID",
            "CYCLE",
        ]
    )

    if duplicates.any():

        n_duplicates = int(
            duplicates.sum()
        )

        raise ValueError(
            f"{dataset_name}: found "
            f"{n_duplicates} duplicate "
            "USUBJID/CYCLE rows."
        )

    # --------------------------------------------------------
    # Target columns are allowed in the dataset,
    # but they must NEVER be used as X.
    # --------------------------------------------------------

    target_columns_present = [
        col
        for col in PREDICTION_TARGET_COLUMNS
        if col in df.columns
    ]

    print(
        "Targets present:",
        target_columns_present,
    )

    # --------------------------------------------------------
    # Target must be binary
    # --------------------------------------------------------

    for col in target_columns_present:

        values = (
            df[col]
            .dropna()
            .unique()
        )

        invalid = [
            value
            for value in values
            if value not in [0, 1]
        ]

        if invalid:

            raise ValueError(
                f"{dataset_name}: target "
                f"{col} contains non-binary "
                f"values: {invalid}"
            )

    print(
        f"✓ {dataset_name} leakage structure "
        "validated."
    )


# ============================================================
# Validate all three splits
# ============================================================

def validate_all_splits():

    from src.utils.config import ML_DATA

    datasets = {
        "TRAIN": ML_DATA / "train_features.csv",
        "CALIBRATION": ML_DATA / "calibration_features.csv",
        "TEST": ML_DATA / "test_features.csv",
    }

    for dataset_name, path in datasets.items():

        df = pd.read_csv(path)

        validate_leakage_dataset(
            df=df,
            dataset_name=dataset_name,
        )


if __name__ == "__main__":
    validate_all_splits()
