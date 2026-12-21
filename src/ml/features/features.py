from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.features.clinical_scores import (
    build_clinical_scores,
)

from src.ml.features.exposure import (
    build_exposure_features,
)

from src.ml.features.temporal import (
    build_temporal_features,
)

from src.ml.features.toxicity import (
    build_toxicity_features,
)

from src.utils.config import ML_DATA

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


SPLIT_FILES = {
    "TRAIN": (
        "train_imputed.csv",
        "train_features.csv",
    ),
    "CALIBRATION": (
        "calibration_imputed.csv",
        "calibration_features.csv",
    ),
    "TEST": (
        "test_imputed.csv",
        "test_features.csv",
    ),
}


def _validate_feature_input(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    required = {
        "USUBJID",
        "CYCLE",
        "TARGET_CYCLE",
        *PREDICTION_TARGET_COLUMNS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{dataset_name}: missing feature "
            f"input columns: {sorted(missing)}"
        )

    if df.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():
        raise ValueError(
            f"{dataset_name}: duplicate "
            "patient-cycle rows."
        )


def _validate_features(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dataset_name: str,
) -> None:

    if len(before) != len(after):
        raise ValueError(
            f"{dataset_name}: feature engineering "
            "changed row count."
        )

    key_columns = [
        "USUBJID",
        "CYCLE",
        "TARGET_CYCLE",
    ]

    before_keys = (
        before[key_columns]
        .reset_index(drop=True)
    )

    after_keys = (
        after[key_columns]
        .reset_index(drop=True)
    )

    if not before_keys.equals(
        after_keys
    ):
        raise ValueError(
            f"{dataset_name}: feature engineering "
            "changed prediction identity."
        )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        if not before[target].reset_index(
            drop=True
        ).equals(
            after[target].reset_index(
                drop=True
            )
        ):
            raise ValueError(
                f"{dataset_name}: target "
                f"{target} changed during "
                "feature engineering."
            )

    numeric = after.select_dtypes(
        include="number"
    )

    if np.isinf(
        numeric.to_numpy()
    ).any():
        raise ValueError(
            f"{dataset_name}: infinite "
            "numeric values detected."
        )

    if after.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():
        raise ValueError(
            f"{dataset_name}: duplicate "
            "patient-cycle rows after "
            "feature engineering."
        )


def build_features_for_dataset(
    input_path,
    output_path,
    dataset_name: str,
) -> pd.DataFrame:

    print(
        f"\n=== Feature engineering: "
        f"{dataset_name} ==="
    )

    before = pd.read_csv(
        input_path
    )

    before = (
        before
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )

    _validate_feature_input(
        before,
        dataset_name,
    )

    result = before.copy()

    # --------------------------------------------------------
    # Deterministic feature engineering only.
    #
    # No statistics are learned from CAL or TEST.
    # --------------------------------------------------------

    result = build_temporal_features(
        result
    )

    result = build_exposure_features(
        result
    )

    result = build_clinical_scores(
        result
    )

    result = build_toxicity_features(
        result
    )

    _validate_features(
        before,
        result,
        dataset_name,
    )

    result.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Rows: {len(result):,}"
    )

    print(
        f"Columns: {result.shape[1]:,}"
    )

    print(
        f"Saved: {output_path}"
    )

    return result


def build_features() -> None:

    print(
        "\n=== Feature engineering pipeline ==="
    )

    for name, (
        input_filename,
        output_filename,
    ) in SPLIT_FILES.items():

        build_features_for_dataset(
            input_path=(
                ML_DATA
                / input_filename
            ),
            output_path=(
                ML_DATA
                / output_filename
            ),
            dataset_name=name,
        )


if __name__ == "__main__":
    build_features()


