"""Apply the approved predictor schema to all data partitions."""

import pandas as pd

from src.ml.feature_selection.policy import predictor_columns
from src.utils.config import ML_DATA
from src.utils.constants import PREDICTION_TARGET_COLUMNS


SPLIT_FILES = {
    "TRAIN": (
        "train_features.csv",
        "train_final.csv",
    ),
    "CALIBRATION": (
        "calibration_features.csv",
        "calibration_final.csv",
    ),
    "TEST": (
        "test_features.csv",
        "test_final.csv",
    ),
}

TRACEABILITY_COLUMNS = [
    "USUBJID",
    "CYCLE",
    "VISIT",
    "VISIT_DATE",
    "TARGET_CYCLE",
]


def select_final_columns(df: pd.DataFrame) -> pd.DataFrame:

    predictors = predictor_columns(df)

    missing = (
        set(PREDICTION_TARGET_COLUMNS)
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing targets: {sorted(missing)}"
        )

    traceability = [
        column
        for column in TRACEABILITY_COLUMNS
        if column in df.columns
        and column not in predictors
    ]

    columns = (
        traceability
        + predictors
        + list(PREDICTION_TARGET_COLUMNS)
    )

    return df[columns].copy()


def build_final_datasets() -> None:

    outputs = {}

    # Load and validate every partition before saving.

    for name, (source, _) in SPLIT_FILES.items():

        df = pd.read_csv(ML_DATA / source)

        if df["USUBJID"].isna().any():
            raise ValueError(
                f"{name}: missing patient identifiers."
            )

        if df.duplicated(["USUBJID", "CYCLE"]).any():
            raise ValueError(
                f"{name}: duplicate patient-cycle rows."
            )

        result = select_final_columns(df)

        for target in PREDICTION_TARGET_COLUMNS:
            if not result[target].isin([0, 1]).all():
                raise ValueError(
                    f"{name}: invalid target {target}."
                )

        outputs[name] = result

    # Every partition must have the same column schema.

    expected_schema = outputs["TRAIN"].columns.tolist()

    for name, df in outputs.items():
        if df.columns.tolist() != expected_schema:
            raise ValueError(
                f"{name}: feature schema differs from TRAIN."
            )

    # Patients must never cross partitions.

    patient_sets = {
        name: set(df["USUBJID"])
        for name, df in outputs.items()
    }

    names = list(patient_sets)

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = patient_sets[left] & patient_sets[right]

            if overlap:
                raise ValueError(
                    f"Patient overlap: {left} vs {right}"
                )

    # Save only after all checks pass.

    for name, (_, destination) in SPLIT_FILES.items():

        df = outputs[name]

        df.to_csv(
            ML_DATA / destination,
            index=False,
        )

        print(
            f"{name}: {len(df):,} rows, "
            f"{df['USUBJID'].nunique()} patients"
        )


if __name__ == "__main__":
    build_final_datasets()

