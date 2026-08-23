from __future__ import annotations

"""
ADC Toxicity Risk Model
=======================

Conformal classification uncertainty using MAPIE 1.5.0.

Release:
    v1.1.0

Base model:
    v1.0.0 frozen XGBoost classifier

Method:
    Split Conformal Classification
    LAC (Least Ambiguous Classifier)

Primary confidence level:
    90%

Important methodological rule:
    The conformal predictor operates on the frozen base model's
    RAW probabilities.

    It does NOT use the existing probability calibrator.

    Therefore:

        XGBoost
             ↓
        raw probability
             ↓
        conformal prediction set

    while the independent post-processing layer remains:

        XGBoost
             ↓
        probability calibration
             ↓
        calibrated probability
             ↓
        threshold

The locked TEST dataset is never used to fit conformal parameters.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mapie.classification import SplitConformalClassifier
from mapie.metrics.classification import (
    classification_coverage_score,
    classification_mean_width_score,
)

from src.utils.config import (
    PROJECT_ROOT,
    ML_DATA,
    REPORTS_DIR,
    MODEL_DIR,
    MODEL_VERSION,
    BASE_MODEL_VERSION,
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

RANDOM_STATE = 42

CONFORMAL_CONFIDENCE_LEVEL = 0.90

CONFORMITY_SCORE = "lac"

BASE_MODEL_DIR = (
    MODEL_DIR
    / BASE_MODEL_VERSION
)

V11_MODEL_DIR = (
    MODEL_DIR
    / MODEL_VERSION
)

CONFORMAL_REPORTS = (
    REPORTS_DIR
    / "conformal"
)


# =============================================================================
# LOAD DATA
# =============================================================================

def load_dataset(
    filename: str,
) -> pd.DataFrame:
    """
    Load a frozen ML dataset.
    """

    path = ML_DATA / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    df = pd.read_csv(path)

    if df.empty:

        raise ValueError(
            f"Dataset is empty:\n{path}"
        )

    return df


# =============================================================================
# BASE MODEL ARTIFACTS
# =============================================================================

def get_base_model_dir(
    target: str,
) -> Path:
    """
    Return the frozen v1.0.0 XGBoost artifact directory.
    """

    return (
        BASE_MODEL_DIR
        / target
        / "xgboost"
    )


def get_v11_model_dir(
    target: str,
) -> Path:
    """
    Return the v1.1.0 XGBoost artifact directory.
    """

    return (
        V11_MODEL_DIR
        / target
        / "xgboost"
    )


def load_base_artifacts(
    target: str,
):
    """
    Load the immutable v1.0.0 model and TRAIN-fitted preprocessor.

    These artifacts are never modified.
    """

    model_dir = get_base_model_dir(
        target
    )

    required = [
        "model.joblib",
        "preprocessor.joblib",
        "processed_feature_names.csv",
        "source_feature_names.csv",
        "metadata.json",
    ]

    for filename in required:

        path = model_dir / filename

        if not path.exists():

            raise FileNotFoundError(
                f"{target}: missing v1.0.0 artifact:\n"
                f"{path}"
            )

    model = joblib.load(
        model_dir
        / "model.joblib"
    )

    preprocessor = joblib.load(
        model_dir
        / "preprocessor.joblib"
    )

    processed_feature_names = pd.read_csv(
        model_dir
        / "processed_feature_names.csv"
    )["feature"].tolist()

    source_feature_names = pd.read_csv(
        model_dir
        / "source_feature_names.csv"
    )["feature"].tolist()

    with open(
        model_dir / "metadata.json",
        "r",
        encoding="utf-8",
    ) as f:

        metadata = json.load(f)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "processed_feature_names": (
            processed_feature_names
        ),
        "source_feature_names": (
            source_feature_names
        ),
        "metadata": metadata,
    }


# =============================================================================
# PREPARE CONFORMALIZATION DATA
# =============================================================================

def prepare_calibration_data(
    calibration_df: pd.DataFrame,
    target: str,
    preprocessor,
):
    """
    Prepare the patient-cycle calibration population.

    IMPORTANT:
        No fitting occurs here.

    The preprocessing object was already fitted on TRAIN in v1.0.0.
    """

    calibration_model = (
        get_modeling_population(
            calibration_df
        )
    )

    X_cal, y_cal = (
        split_features_target(
            calibration_model,
            target,
        )
    )

    X_cal = prepare_clinical_features(
        X_cal,
        dataset_name="CONFORMAL_CALIBRATION",
    )

    X_cal_processed = (
        preprocessor.transform(
            X_cal
        )
    )

    y_cal = (
        pd.to_numeric(
            y_cal,
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    return {
        "df": calibration_model.reset_index(
            drop=True
        ),
        "X": X_cal,
        "X_processed": X_cal_processed,
        "y": y_cal,
    }


# =============================================================================
# COPY V1.0 MODEL PACKAGE
# =============================================================================

def initialize_v11_package(
    target: str,
):
    """
    Create the v1.1.0 package starting from the immutable v1.0.0 artifacts.

    We copy the base model/preprocessor manifests into the new release,
    then add conformal-specific artifacts.

    v1.0.0 remains untouched.
    """

    source_dir = get_base_model_dir(
        target
    )

    destination_dir = get_v11_model_dir(
        target
    )

    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    copy_files = [
        "model.joblib",
        "preprocessor.joblib",
        "processed_feature_names.csv",
        "source_feature_names.csv",
    ]

    for filename in copy_files:

        source = (
            source_dir
            / filename
        )

        destination = (
            destination_dir
            / filename
        )

        shutil.copy2(
            source,
            destination,
        )

    return destination_dir


# =============================================================================
# BUILD CONFORMAL CLASSIFIER
# =============================================================================

def build_conformal_classifier(
    model,
) -> SplitConformalClassifier:
    """
    Create a MAPIE SplitConformalClassifier around the frozen model.

    prefit=True means the underlying XGBoost model is NOT refitted.

    The conformity scores are estimated only from the
    conformalization/calibration dataset.
    """

    conformal_classifier = (
        SplitConformalClassifier(
            estimator=model,

            confidence_level=(
                CONFORMAL_CONFIDENCE_LEVEL
            ),

            conformity_score=(
                CONFORMITY_SCORE
            ),

            prefit=True,

            random_state=RANDOM_STATE,
        )
    )

    return conformal_classifier


# =============================================================================
# CONFORMAL SET DECODING
# =============================================================================

def decode_prediction_sets(
    predicted_labels: np.ndarray,
    predicted_sets: np.ndarray,
    raw_probabilities: np.ndarray,
):
    """
    Convert MAPIE prediction-set output into an analysis-friendly table.

    For binary classification, the possible sets are:

        {0}
        {1}
        {0,1}

    {0,1} is an ambiguous / abstention-compatible result:
    the conformal procedure does not identify a single label
    at the requested confidence level.
    """

    predicted_sets = np.asarray(
        predicted_sets,
        dtype=bool,
    )

    raw_probabilities = np.asarray(
        raw_probabilities,
        dtype=float,
    )

    predicted_labels = np.asarray(
        predicted_labels,
        dtype=int,
    )

    if predicted_sets.ndim != 3:

        raise ValueError(
            "Expected prediction-set array with shape "
            "(n_samples, n_classes, n_confidence_levels). "
            f"Received shape: {predicted_sets.shape}"
        )

    # We use the first / only confidence level.
    sets = (
        predicted_sets[:, :, 0]
    )

    rows = []

    for i in range(
        len(sets)
    ):

        included_labels = (
            np.flatnonzero(
                sets[i]
            )
            .astype(int)
            .tolist()
        )

        if included_labels == [0]:

            set_label = "{0}"

            uncertainty_state = (
                "CERTAIN_NEGATIVE"
            )

        elif included_labels == [1]:

            set_label = "{1}"

            uncertainty_state = (
                "CERTAIN_POSITIVE"
            )

        elif included_labels == [
            0,
            1,
        ]:

            set_label = "{0,1}"

            uncertainty_state = (
                "AMBIGUOUS"
            )

        else:

            set_label = "{}"

            uncertainty_state = (
                "INVALID"
            )

        rows.append({
            "RAW_PROBABILITY": (
                float(
                    raw_probabilities[i]
                )
            ),

            "CONFORMAL_PREDICTED_LABEL": (
                int(
                    predicted_labels[i]
                )
            ),

            "CONFORMAL_SET": (
                set_label
            ),

            "CONFORMAL_SET_SIZE": (
                int(
                    len(
                        included_labels
                    )
                )
            ),

            "UNCERTAINTY_STATE": (
                uncertainty_state
            ),
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# METRICS
# =============================================================================

def calculate_conformal_metrics(
    y_true: np.ndarray,
    predicted_sets: np.ndarray,
) -> dict:
    """
    Calculate empirical coverage and mean prediction-set size.

    These are descriptive diagnostics on the conformalization
    dataset. They are NOT an unbiased external performance estimate.
    """

    coverage = float(
        classification_coverage_score(
            y_true,
            predicted_sets,
        )[0]
    )

    mean_width = float(
        classification_mean_width_score(
            predicted_sets,
        )[0]
    )

    set_sizes = (
        predicted_sets[:, :, 0]
        .sum(axis=1)
    )

    return {
        "N": int(
            len(y_true)
        ),

        "Events": int(
            y_true.sum()
        ),

        "Prevalence": float(
            y_true.mean()
        ),

        "Target_Coverage": float(
            CONFORMAL_CONFIDENCE_LEVEL
        ),

        "Empirical_Coverage": (
            coverage
        ),

        "Mean_Set_Size": (
            mean_width
        ),

        "Singleton_Rate": float(
            np.mean(
                set_sizes == 1
            )
        ),

        "Ambiguous_Rate": float(
            np.mean(
                set_sizes == 2
            )
        ),
    }


# =============================================================================
# COVERAGE BY CYCLE
# =============================================================================

def coverage_by_cycle(
    df: pd.DataFrame,
    y_true: np.ndarray,
    predicted_sets: np.ndarray,
) -> pd.DataFrame:
    """
    Calculate empirical conformal coverage by treatment cycle.

    This is a diagnostic for temporal heterogeneity.
    """

    sets = (
        predicted_sets[:, :, 0]
    )

    rows = []

    work = pd.DataFrame({
        "CYCLE": (
            df["CYCLE"]
            .astype(int)
            .to_numpy()
        ),

        "Y_TRUE": y_true,

        "COVERED": (
            np.take_along_axis(
                sets,
                y_true.reshape(
                    -1,
                    1,
                ),
                axis=1,
            )
            .ravel()
            .astype(bool)
        ),

        "SET_SIZE": (
            sets.sum(axis=1)
        ),
    })

    for cycle, group in (
        work.groupby(
            "CYCLE",
            sort=True,
        )
    ):

        rows.append({
            "CYCLE": int(cycle),

            "N": int(
                len(group)
            ),

            "Events": int(
                group["Y_TRUE"].sum()
            ),

            "Coverage": float(
                group["COVERED"].mean()
            ),

            "Mean_Set_Size": float(
                group["SET_SIZE"].mean()
            ),
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# SAVE PLOT
# =============================================================================

def save_set_size_plot(
    decoded: pd.DataFrame,
    output_path: Path,
    target: str,
):
    """
    Save the distribution of prediction-set states.
    """

    counts = (
        decoded[
            "UNCERTAINTY_STATE"
        ]
        .value_counts()
        .reindex(
            [
                "CERTAIN_NEGATIVE",
                "CERTAIN_POSITIVE",
                "AMBIGUOUS",
                "INVALID",
            ],
            fill_value=0,
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        counts.index,
        counts.values,
    )

    ax.set_ylabel(
        "Number of observations"
    )

    ax.set_xlabel(
        "Conformal uncertainty state"
    )

    ax.set_title(
        f"Conformal Prediction Sets | {target}"
    )

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# =============================================================================
# SAVE METADATA
# =============================================================================

def save_conformal_metadata(
    target: str,
    output_dir: Path,
    model_dir: Path,
    metrics: dict,
):
    """
    Save the conformal methodological metadata.
    """

    metadata = {
        "model_version": MODEL_VERSION,

        "base_model_version": (
            BASE_MODEL_VERSION
        ),

        "target": target,

        "method": (
            "SplitConformalClassifier"
        ),

        "conformity_score": (
            CONFORMITY_SCORE
        ),

        "confidence_level": (
            CONFORMAL_CONFIDENCE_LEVEL
        ),

        "alpha": (
            1.0
            - CONFORMAL_CONFIDENCE_LEVEL
        ),

        "base_probability_source": (
            "raw_XGBoost_predict_proba"
        ),

        "base_model_refit_for_conformal": (
            False
        ),

        "conformalization_dataset": (
            "calibration_final.csv"
        ),

        "conformalization_population": (
            "rows_with_observed_next_cycle"
        ),

        "test_used_for_conformal_fit": (
            False
        ),

        "prediction_set_semantics": {
            "{0}": (
                "negative class is included only"
            ),

            "{1}": (
                "positive class is included only"
            ),

            "{0,1}": (
                "both classes included; "
                "prediction is conformally ambiguous"
            ),
        },

        "longitudinal_dependence_note": (
            "Patient-cycle observations are repeated "
            "within patient. Coverage interpretation "
            "requires the relevant exchangeability "
            "assumption and should not be interpreted "
            "as unconditional independent-row coverage."
        ),

        "base_model_artifacts": {
            "model": "model.joblib",

            "preprocessor": (
                "preprocessor.joblib"
            ),

            "processed_features": (
                "processed_feature_names.csv"
            ),

            "source_features": (
                "source_feature_names.csv"
            ),
        },

        "conformal_artifact": (
            "conformal.joblib"
        ),

        "diagnostic_metrics": metrics,

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
    }

    with open(
        output_dir
        / "conformal_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )

    return metadata


# =============================================================================
# RUN ONE TARGET
# =============================================================================

def run_conformal_target(
    target: str,
    calibration_df: pd.DataFrame,
):
    """
    Fit the conformalization layer for a single toxicity endpoint.

    No TEST observations are used here.
    """

    print()
    print("=" * 80)
    print(
        f"CONFORMAL UNCERTAINTY | {target}"
    )
    print("=" * 80)

    print(
        f"Base model version : "
        f"{BASE_MODEL_VERSION}"
    )

    print(
        f"Release version    : "
        f"{MODEL_VERSION}"
    )

    print(
        f"Confidence level   : "
        f"{CONFORMAL_CONFIDENCE_LEVEL:.2f}"
    )

    print(
        f"Conformity score   : "
        f"{CONFORMITY_SCORE}"
    )

    # -------------------------------------------------------------------------
    # Load frozen base artifacts
    # -------------------------------------------------------------------------

    base = load_base_artifacts(
        target
    )

    model = base["model"]

    preprocessor = (
        base["preprocessor"]
    )

    # -------------------------------------------------------------------------
    # Initialize v1.1 package
    # -------------------------------------------------------------------------

    model_dir = (
        initialize_v11_package(
            target
        )
    )

    report_dir = (
        CONFORMAL_REPORTS
        / target
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Prepare calibration data
    # -------------------------------------------------------------------------

    cal_data = (
        prepare_calibration_data(
            calibration_df=(
                calibration_df
            ),
            target=target,
            preprocessor=(
                preprocessor
            ),
        )
    )

    X_cal_processed = (
        cal_data["X_processed"]
    )

    y_cal = cal_data["y"]

    print(
        f"Conformalization rows : "
        f"{len(y_cal):,}"
    )

    print(
        f"Conformalization patients : "
        f"{cal_data['df']['USUBJID'].nunique():,}"
    )

    print(
        f"Positive rows : "
        f"{int(y_cal.sum()):,}"
    )

    # -------------------------------------------------------------------------
    # Verify the estimator is already fitted
    # -------------------------------------------------------------------------

    if not hasattr(
        model,
        "predict_proba",
    ):

        raise ValueError(
            f"{target}: frozen model does not "
            "provide predict_proba()."
        )

    # -------------------------------------------------------------------------
    # Build MAPIE conformal classifier
    # -------------------------------------------------------------------------

    conformal_classifier = (
        build_conformal_classifier(
            model
        )
    )

    # -------------------------------------------------------------------------
    # Fit conformity scores
    #
    # IMPORTANT:
    # MAPIE does NOT refit the base model because
    # prefit=True.
    # -------------------------------------------------------------------------

    conformal_classifier = (
        conformal_classifier
        .conformalize(
            X_cal_processed,
            y_cal,
        )
    )

    # -------------------------------------------------------------------------
    # Calibration-set conformal predictions
    #
    # These are diagnostic only.
    # They are not an external validation estimate.
    # -------------------------------------------------------------------------

    predicted_labels, predicted_sets = (
        conformal_classifier
        .predict_set(
            X_cal_processed
        )
    )

    predicted_labels = np.asarray(
        predicted_labels,
        dtype=int,
    )

    predicted_sets = np.asarray(
        predicted_sets,
        dtype=bool,
    )

    # -------------------------------------------------------------------------
    # Raw base-model probabilities
    # -------------------------------------------------------------------------

    raw_probabilities = (
        model
        .predict_proba(
            X_cal_processed
        )[:, 1]
    )

    # -------------------------------------------------------------------------
    # Decode prediction sets
    # -------------------------------------------------------------------------

    decoded = (
        decode_prediction_sets(
            predicted_labels,
            predicted_sets,
            raw_probabilities,
        )
    )

    conformal_predictions = pd.concat(
        [
            cal_data["df"][
                [
                    "USUBJID",
                    "CYCLE",
                    target,
                ]
            ].reset_index(drop=True),

            decoded.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    metrics = (
        calculate_conformal_metrics(
            y_true=y_cal,
            predicted_sets=(
                predicted_sets
            ),
        )
    )

    print()
    print(
        "CONFORMALIZATION DIAGNOSTICS"
    )

    for key, value in metrics.items():

        if isinstance(
            value,
            float,
        ):

            print(
                f"{key:25s}: "
                f"{value:.4f}"
            )

        else:

            print(
                f"{key:25s}: "
                f"{value}"
            )

    # -------------------------------------------------------------------------
    # Coverage by cycle
    # -------------------------------------------------------------------------

    cycle_metrics = (
        coverage_by_cycle(
            cal_data["df"],
            y_cal,
            predicted_sets,
        )
    )

    # -------------------------------------------------------------------------
    # Save predictions
    # -------------------------------------------------------------------------

    conformal_predictions.to_csv(
        report_dir
        / "conformal_calibration_predictions.csv",
        index=False,
    )

    cycle_metrics.to_csv(
        report_dir
        / "coverage_by_cycle.csv",
        index=False,
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        report_dir
        / "conformal_summary.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Save set-state plot
    # -------------------------------------------------------------------------

    save_set_size_plot(
        decoded=decoded,
        output_path=(
            report_dir
            / "prediction_set_states.png"
        ),
        target=target,
    )

    # -------------------------------------------------------------------------
    # Save MAPIE artifact
    # -------------------------------------------------------------------------

    joblib.dump(
        conformal_classifier,
        model_dir
        / "conformal.joblib",
    )

    # -------------------------------------------------------------------------
    # Save metadata
    # -------------------------------------------------------------------------

    save_conformal_metadata(
        target=target,
        output_dir=report_dir,
        model_dir=model_dir,
        metrics=metrics,
    )

    print()
    print(
        f"Conformal artifact saved -> "
        f"{model_dir / 'conformal.joblib'}"
    )

    print(
        f"Reports saved -> "
        f"{report_dir}"
    )

    return {
        "target": target,
        "conformal": (
            conformal_classifier
        ),
        "metrics": metrics,
        "predictions": conformal_predictions,
        "model_dir": model_dir,
    }


# =============================================================================
# UPDATE V1.1 MODEL METADATA
# =============================================================================

def update_v11_metadata(
    target: str,
    conformal_metrics: dict,
):
    """
    Update the v1.1 package metadata after conformal artifacts
    have been successfully created.
    """

    model_dir = get_v11_model_dir(
        target
    )

    metadata_path = (
        model_dir
        / "metadata.json"
    )

    if metadata_path.exists():

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as f:

            metadata = json.load(f)

    else:

        metadata = {}

    metadata[
        "version"
    ] = MODEL_VERSION

    metadata[
        "target"
    ] = target

    metadata[
        "status"
    ] = (
        "frozen_with_conformal_uncertainty"
    )

    metadata[
        "base_model_version"
    ] = BASE_MODEL_VERSION

    metadata[
        "conformal"
    ] = {
        "implemented": True,

        "method": (
            "SplitConformalClassifier"
        ),

        "conformity_score": (
            CONFORMITY_SCORE
        ),

        "confidence_level": (
            CONFORMAL_CONFIDENCE_LEVEL
        ),

        "conformalization_dataset": (
            "calibration_final.csv"
        ),

        "artifact": (
            "conformal.joblib"
        ),

        "calibration_diagnostics": (
            conformal_metrics
        ),
    }

    metadata[
        "calibration"
    ] = (
        "existing_probability_calibrator"
    )

    metadata[
        "threshold_status"
    ] = (
        "existing_calibration_based"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )


# =============================================================================
# MAIN
# =============================================================================

def run_conformal():
    """
    Fit conformal uncertainty for all four toxicity endpoints.

    TEST remains untouched by the fitting process.
    """

    print("=" * 80)
    print(
        "V1.1.0 CONFORMAL CLASSIFICATION UNCERTAINTY"
    )
    print("=" * 80)

    print(
        f"Base model version : "
        f"{BASE_MODEL_VERSION}"
    )

    print(
        f"New package version : "
        f"{MODEL_VERSION}"
    )

    if MODEL_VERSION == BASE_MODEL_VERSION:

        raise RuntimeError(
            "MODEL_VERSION must be different from "
            "BASE_MODEL_VERSION for v1.1.0 conformal release."
        )

    if MODEL_VERSION != "v1.1.0":

        print(
            "\nWARNING: expected release version "
            "'v1.1.0'. Current value is "
            f"'{MODEL_VERSION}'."
        )

    calibration_df = load_dataset(
        "calibration_final.csv"
    )

    print(
        f"\nCalibration source rows: "
        f"{len(calibration_df):,}"
    )

    print(
        f"Calibration patients: "
        f"{calibration_df['USUBJID'].nunique():,}"
    )

    results = []

    for target in TARGETS:

        result = (
            run_conformal_target(
                target=target,
                calibration_df=(
                    calibration_df
                ),
            )
        )

        update_v11_metadata(
            target=target,
            conformal_metrics=(
                result["metrics"]
            ),
        )

        results.append(
            result
        )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    summary = pd.DataFrame([
        {
            "Target": result["target"],
            **result["metrics"],
            "Model_Version": MODEL_VERSION,
            "Base_Model_Version": (
                BASE_MODEL_VERSION
            ),
        }
        for result in results
    ])

    CONFORMAL_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        CONFORMAL_REPORTS
        / "conformal_summary_all_targets.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "CONFORMALIZATION COMPLETE"
    )
    print("=" * 80)

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Summary saved -> "
        f"{summary_path}"
    )


if __name__ == "__main__":
    run_conformal()
