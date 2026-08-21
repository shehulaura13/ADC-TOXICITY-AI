from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
    MODEL_VERSION,
)

from src.ml.analysis._common import (
    TARGETS,
    get_model_dir,
)

from src.ml.training.population import (
    get_modeling_population,
)


# =============================================================================
# CONFIG
# =============================================================================

FINAL_VALIDATION_DIR = (
    REPORTS_DIR
    / "final_validation"
)

FINAL_TEST_REPORTS = (
    REPORTS_DIR
    / "final_test"
)


# =============================================================================
# HELPERS
# =============================================================================

def load_csv(
    path: Path,
) -> pd.DataFrame:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    return pd.read_csv(path)


# =============================================================================
# DATASET SPLIT VALIDATION
# =============================================================================

def assert_disjoint_patients(
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    test_df: pd.DataFrame,
):

    train_patients = set(
        train_df["USUBJID"]
    )

    calibration_patients = set(
        calibration_df["USUBJID"]
    )

    test_patients = set(
        test_df["USUBJID"]
    )

    if (
        train_patients
        & calibration_patients
    ):

        raise AssertionError(
            "Patient overlap between TRAIN "
            "and CALIBRATION."
        )

    if (
        train_patients
        & test_patients
    ):

        raise AssertionError(
            "Patient overlap between TRAIN "
            "and TEST."
        )

    if (
        calibration_patients
        & test_patients
    ):

        raise AssertionError(
            "Patient overlap between CALIBRATION "
            "and TEST."
        )


def validate_dataset_split():

    print()
    print("=" * 80)
    print(
        "DATASET SPLIT VALIDATION"
    )
    print("=" * 80)

    train_df = load_csv(
        ML_DATA
        / "train_final.csv"
    )

    calibration_df = load_csv(
        ML_DATA
        / "calibration_final.csv"
    )

    test_df = load_csv(
        ML_DATA
        / "test_final.csv"
    )

    assert_disjoint_patients(
        train_df,
        calibration_df,
        test_df,
    )

    print(
        f"TRAIN rows       : {len(train_df):,}"
    )

    print(
        f"CALIBRATION rows : {len(calibration_df):,}"
    )

    print(
        f"TEST rows        : {len(test_df):,}"
    )

    print(
        f"TRAIN patients       : "
        f"{train_df['USUBJID'].nunique():,}"
    )

    print(
        f"CALIBRATION patients : "
        f"{calibration_df['USUBJID'].nunique():,}"
    )

    print(
        f"TEST patients        : "
        f"{test_df['USUBJID'].nunique():,}"
    )

    print(
        "\nPASS: patient-level split is disjoint."
    )

    return (
        train_df,
        calibration_df,
        test_df,
    )


# =============================================================================
# MODEL ARTIFACT VALIDATION
# =============================================================================

def validate_model_artifacts(
    target: str,
):

    model_dir = get_model_dir(
        target
    )

    required_files = [
        "model.joblib",
        "preprocessor.joblib",
        "processed_feature_names.csv",
        "metadata.json",
        "calibrator.joblib",
        "threshold.joblib",
    ]

    for filename in required_files:

        path = (
            model_dir
            / filename
        )

        if not path.exists():

            raise FileNotFoundError(
                f"{target}: missing artifact:\n{path}"
            )

    model = joblib.load(
        model_dir
        / "model.joblib"
    )

    preprocessor = joblib.load(
        model_dir
        / "preprocessor.joblib"
    )

    calibrator = joblib.load(
        model_dir
        / "calibrator.joblib"
    )

    threshold_artifact = joblib.load(
        model_dir
        / "threshold.joblib"
    )

    feature_names = pd.read_csv(
        model_dir
        / "processed_feature_names.csv"
    )[
        "feature"
    ].tolist()

    with open(
        model_dir
        / "metadata.json",
        "r",
        encoding="utf-8",
    ) as f:

        metadata = json.load(f)

    # -------------------------------------------------------------------------
    # Version
    # -------------------------------------------------------------------------

    if metadata.get("version") != MODEL_VERSION:

        raise AssertionError(
            f"{target}: metadata version "
            f"{metadata.get('version')} != "
            f"expected {MODEL_VERSION}"
        )

    # -------------------------------------------------------------------------
    # Target
    # -------------------------------------------------------------------------

    if metadata.get("target") != target:

        raise AssertionError(
            f"{target}: metadata target "
            f"{metadata.get('target')} != target."
        )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------

    model_feature_count = getattr(
        model,
        "n_features_in_",
        None,
    )

    if model_feature_count is None:

        raise AssertionError(
            f"{target}: model has no n_features_in_."
        )

    if (
        int(model_feature_count)
        != len(feature_names)
    ):

        raise AssertionError(
            f"{target}: model feature count "
            f"{model_feature_count} != "
            f"manifest count {len(feature_names)}"
        )

    # -------------------------------------------------------------------------
    # Preprocessor
    # -------------------------------------------------------------------------

    if not hasattr(
        preprocessor,
        "transform",
    ):

        raise AssertionError(
            f"{target}: invalid preprocessor."
        )

    # -------------------------------------------------------------------------
    # Calibrator
    # -------------------------------------------------------------------------

    if not hasattr(
        calibrator,
        "predict_proba",
    ):

        raise AssertionError(
            f"{target}: invalid calibrator."
        )

    # -------------------------------------------------------------------------
    # Threshold
    # -------------------------------------------------------------------------

    if threshold_artifact.get(
        "target"
    ) != target:

        raise AssertionError(
            f"{target}: threshold artifact "
            "target mismatch."
        )

    threshold = float(
        threshold_artifact[
            "threshold"
        ]
    )

    if not 0 < threshold < 1:

        raise AssertionError(
            f"{target}: invalid threshold "
            f"{threshold}"
        )

    print(
        f"{target}: model version      = "
        f"{MODEL_VERSION}"
    )

    print(
        f"{target}: processed features = "
        f"{len(feature_names):,}"
    )

    print(
        f"{target}: selected threshold = "
        f"{threshold:.4f}"
    )

    print(
        "PASS: model/post-processing artifacts "
        "are internally consistent."
    )


# =============================================================================
# FINAL TEST PREDICTION VALIDATION
# =============================================================================

def validate_test_predictions(
    target: str,
    test_df: pd.DataFrame,
):

    prediction_path = (
        FINAL_TEST_REPORTS
        / target
        / "final_test_predictions.csv"
    )

    prediction_df = load_csv(
        prediction_path
    )

    required = [
        "USUBJID",
        "CYCLE",
        target,
        "RAW_PROBABILITY",
        "CALIBRATED_PROBABILITY",
        "SELECTED_THRESHOLD",
        "PREDICTED_CLASS",
        "ERROR_TYPE",
        "THRESHOLD_DISTANCE",
    ]

    missing = [
        col
        for col in required
        if col not in prediction_df.columns
    ]

    if missing:

        raise AssertionError(
            f"{target}: final TEST prediction "
            f"file missing columns: {missing}"
        )

    eligible_test = (
        get_modeling_population(
            test_df
        )
    )

    # -------------------------------------------------------------------------
    # Row count
    # -------------------------------------------------------------------------

    if len(prediction_df) != len(
        eligible_test
    ):

        raise AssertionError(
            f"{target}: prediction rows "
            f"{len(prediction_df)} != "
            f"eligible TEST rows "
            f"{len(eligible_test)}"
        )

    # -------------------------------------------------------------------------
    # Patient-cycle keys
    # -------------------------------------------------------------------------

    expected_keys = (
        eligible_test[
            [
                "USUBJID",
                "CYCLE",
            ]
        ]
        .sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(drop=True)
    )

    actual_keys = (
        prediction_df[
            [
                "USUBJID",
                "CYCLE",
            ]
        ]
        .sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(drop=True)
    )

    if not expected_keys.equals(
        actual_keys
    ):

        raise AssertionError(
            f"{target}: final TEST prediction "
            "patient-cycle keys do not match "
            "eligible TEST."
        )

    # -------------------------------------------------------------------------
    # Target consistency
    # -------------------------------------------------------------------------

    expected_y = (
        eligible_test[
            [
                "USUBJID",
                "CYCLE",
                target,
            ]
        ]
        .sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(drop=True)
    )

    actual_y = (
        prediction_df[
            [
                "USUBJID",
                "CYCLE",
                target,
            ]
        ]
        .sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(drop=True)
    )

    if not expected_y.equals(
        actual_y
    ):

        raise AssertionError(
            f"{target}: final TEST target values "
            "do not match TEST dataset."
        )

    # -------------------------------------------------------------------------
    # Probability validity
    # -------------------------------------------------------------------------

    for column in [
        "RAW_PROBABILITY",
        "CALIBRATED_PROBABILITY",
    ]:

        probabilities = (
            pd.to_numeric(
                prediction_df[column],
                errors="raise",
            )
            .astype(float)
            .to_numpy()
        )

        if not np.isfinite(
            probabilities
        ).all():

            raise AssertionError(
                f"{target}: {column} contains "
                "non-finite values."
            )

        if (
            (probabilities < 0)
            | (probabilities > 1)
        ).any():

            raise AssertionError(
                f"{target}: {column} contains "
                "values outside [0,1]."
            )

    # -------------------------------------------------------------------------
    # Threshold validation
    # -------------------------------------------------------------------------

    threshold_values = (
        pd.to_numeric(
            prediction_df[
                "SELECTED_THRESHOLD"
            ],
            errors="raise",
        )
        .astype(float)
        .to_numpy()
    )

    if not np.isfinite(
        threshold_values
    ).all():

        raise AssertionError(
            f"{target}: SELECTED_THRESHOLD "
            "contains non-finite values."
        )

    if not np.allclose(
        threshold_values,
        threshold_values[0],
    ):

        raise AssertionError(
            f"{target}: multiple selected "
            "thresholds found."
        )

    threshold = float(
        threshold_values[0]
    )

    if not 0 < threshold < 1:

        raise AssertionError(
            f"{target}: invalid threshold "
            f"{threshold}"
        )

    # -------------------------------------------------------------------------
    # Predicted class validation
    # -------------------------------------------------------------------------

    predicted_class = (
        prediction_df[
            "PREDICTED_CLASS"
        ]
        .astype(int)
        .to_numpy()
    )

    calibrated_probability = (
        prediction_df[
            "CALIBRATED_PROBABILITY"
        ]
        .astype(float)
        .to_numpy()
    )

    expected_class = (
        calibrated_probability
        >= threshold
    ).astype(int)

    if not np.array_equal(
        predicted_class,
        expected_class,
    ):

        raise AssertionError(
            f"{target}: PREDICTED_CLASS does not "
            "match calibrated probability + threshold."
        )

    # -------------------------------------------------------------------------
    # Error type validation
    # -------------------------------------------------------------------------

    y_true = (
        prediction_df[target]
        .astype(int)
        .to_numpy()
    )

    expected_error = np.select(
        [
            (y_true == 1)
            & (predicted_class == 1),

            (y_true == 0)
            & (predicted_class == 1),

            (y_true == 0)
            & (predicted_class == 0),

            (y_true == 1)
            & (predicted_class == 0),
        ],
        [
            "TP",
            "FP",
            "TN",
            "FN",
        ],
        default="UNKNOWN",
    )

    actual_error = (
        prediction_df[
            "ERROR_TYPE"
        ]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        actual_error,
        expected_error,
    ):

        raise AssertionError(
            f"{target}: ERROR_TYPE does not "
            "match target + predicted class."
        )

    # -------------------------------------------------------------------------
    # Threshold distance validation
    # -------------------------------------------------------------------------

    expected_distance = np.abs(
        calibrated_probability
        - threshold
    )

    actual_distance = (
        prediction_df[
            "THRESHOLD_DISTANCE"
        ]
        .astype(float)
        .to_numpy()
    )

    if not np.allclose(
        actual_distance,
        expected_distance,
    ):

        raise AssertionError(
            f"{target}: THRESHOLD_DISTANCE is inconsistent."
        )

    print(
        f"{target}: final TEST predictions validated."
    )

    print(
        f"{target}: TEST rows = "
        f"{len(prediction_df):,}"
    )

    print(
        f"{target}: selected threshold = "
        f"{threshold:.4f}"
    )


# =============================================================================
# POST-PROCESSING SOURCE VALIDATION
# =============================================================================

def validate_postprocessing_sources(
    target: str,
):

    model_dir = get_model_dir(
        target
    )

    calibrator_path = (
        model_dir
        / "calibrator.joblib"
    )

    threshold_path = (
        model_dir
        / "threshold.joblib"
    )

    calibration_predictions = (
        REPORTS_DIR
        / "calibration"
        / target
        / "calibration_predictions.csv"
    )

    threshold_selection = (
        REPORTS_DIR
        / "threshold"
        / target
        / "selected_threshold.csv"
    )

    for path in [
        calibrator_path,
        threshold_path,
        calibration_predictions,
        threshold_selection,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"{target}: missing post-processing source:\n"
                f"{path}"
            )

    selected_threshold_df = pd.read_csv(
        threshold_selection
    )

    if selected_threshold_df.empty:

        raise AssertionError(
            f"{target}: selected threshold report is empty."
        )

    report_threshold = float(
        selected_threshold_df[
            "Threshold"
        ].iloc[0]
    )

    threshold_artifact = joblib.load(
        threshold_path
    )

    artifact_threshold = float(
        threshold_artifact[
            "threshold"
        ]
    )

    if not np.isclose(
        report_threshold,
        artifact_threshold,
    ):

        raise AssertionError(
            f"{target}: selected threshold CSV "
            "does not match threshold.joblib."
        )

    if (
        threshold_artifact.get(
            "selection_dataset"
        )
        != "calibration"
    ):

        raise AssertionError(
            f"{target}: threshold was not "
            "selected from CALIBRATION."
        )

    print(
        f"{target}: calibration artifact  PASS"
    )

    print(
        f"{target}: threshold artifact    PASS"
    )

    print(
        f"{target}: threshold source       CALIBRATION"
    )


# =============================================================================
# TARGET VALIDATION
# =============================================================================

def validate_target(
    target: str,
    test_df: pd.DataFrame,
):

    print()
    print("=" * 80)
    print(
        f"FINAL VALIDATION | {target}"
    )
    print("=" * 80)

    validate_model_artifacts(
        target
    )

    validate_test_predictions(
        target,
        test_df,
    )

    validate_postprocessing_sources(
        target
    )

    print(
        f"\nPASS: {target} validation complete."
    )


# =============================================================================
# MAIN
# =============================================================================

def run_final_validation():

    print("=" * 80)
    print(
        "FINAL FROZEN MODEL VALIDATION"
    )
    print("=" * 80)

    (
        train_df,
        calibration_df,
        test_df,
    ) = validate_dataset_split()

    for target in TARGETS:

        validate_target(
            target,
            test_df,
        )

    FINAL_VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame(
        [
            {
                "Target": target,
                "Model_Version": MODEL_VERSION,
                "Status": "PASS",
            }
            for target in TARGETS
        ]
    )

    summary.to_csv(
        FINAL_VALIDATION_DIR
        / "validation_summary.csv",
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "FINAL VALIDATION PASSED"
    )
    print("=" * 80)


if __name__ == "__main__":
    run_final_validation()
