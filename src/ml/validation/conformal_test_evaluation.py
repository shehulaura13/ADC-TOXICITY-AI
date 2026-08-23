from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mapie.metrics.classification import (
    classification_coverage_score,
    classification_mean_width_score,
)

from src.utils.config import (
    ML_DATA,
    MODEL_DIR,
    MODEL_VERSION,
    REPORTS_DIR,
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

BASE_MODEL_VERSION = "v1.0.0"

CONFORMAL_CONFIDENCE_LEVEL = 0.90

CONFORMAL_ROOT = (
    REPORTS_DIR / "conformal_test"
)

FINAL_TEST_ROOT = (
    ML_DATA / "final_test"
)

MODEL_ROOT = (
    MODEL_DIR / MODEL_VERSION
)


# =============================================================================
# PATHS
# =============================================================================

def get_model_dir(
    target: str,
) -> Path:

    return (
        MODEL_ROOT
        / target
        / "xgboost"
    )


def load_test_dataset() -> pd.DataFrame:

    path = (
        ML_DATA
        / "test_final.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"TEST dataset not found:\n{path}"
        )

    df = pd.read_csv(path)

    if df.empty:

        raise ValueError(
            f"TEST dataset is empty:\n{path}"
        )

    return df


# =============================================================================
# LOAD FROZEN V1.1 ARTIFACTS
# =============================================================================

def load_conformal_package(
    target: str,
):

    model_dir = get_model_dir(
        target
    )

    required_files = [
        "model.joblib",
        "preprocessor.joblib",
        "conformal.joblib",
        "metadata.json",
    ]

    for filename in required_files:

        path = (
            model_dir
            / filename
        )

        if not path.exists():

            raise FileNotFoundError(
                f"{target}: missing required "
                f"v1.1.0 artifact:\n{path}"
            )

    model = joblib.load(
        model_dir
        / "model.joblib"
    )

    preprocessor = joblib.load(
        model_dir
        / "preprocessor.joblib"
    )

    conformal = joblib.load(
        model_dir
        / "conformal.joblib"
    )

    with open(
        model_dir / "metadata.json",
        "r",
        encoding="utf-8",
    ) as f:

        metadata = json.load(f)

    # -------------------------------------------------------------------------
    # Version safety checks
    # -------------------------------------------------------------------------

    if metadata.get(
        "version"
    ) != MODEL_VERSION:

        raise AssertionError(
            f"{target}: artifact version "
            f"{metadata.get('version')} != "
            f"expected {MODEL_VERSION}"
        )

    if metadata.get(
        "base_model_version"
    ) != BASE_MODEL_VERSION:

        raise AssertionError(
            f"{target}: base model version "
            f"{metadata.get('base_model_version')} != "
            f"expected {BASE_MODEL_VERSION}"
        )

    if not hasattr(
        conformal,
        "predict_set",
    ):

        raise AssertionError(
            f"{target}: invalid conformal artifact."
        )

    return {
        "model": model,
        "preprocessor": preprocessor,
        "conformal": conformal,
        "metadata": metadata,
    }


# =============================================================================
# PREPARE LOCKED TEST
# =============================================================================

def prepare_test_data(
    test_df: pd.DataFrame,
    target: str,
    preprocessor,
):

    test_model = (
        get_modeling_population(
            test_df
        )
    )

    X_test, y_test = (
        split_features_target(
            test_model,
            target,
        )
    )

    X_test = prepare_clinical_features(
        X_test,
        dataset_name=(
            "CONFORMAL_FINAL_TEST"
        ),
    )

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )

    y_test = (
        pd.to_numeric(
            y_test,
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    return {
        "df": (
            test_model
            .reset_index(drop=True)
        ),

        "X": X_test,

        "X_processed": (
            X_test_processed
        ),

        "y": y_test,
    }


# =============================================================================
# DECODE SETS
# =============================================================================

def decode_prediction_sets(
    y_pred: np.ndarray,
    y_pred_set: np.ndarray,
    raw_probability: np.ndarray,
):

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    y_pred_set = np.asarray(
        y_pred_set,
        dtype=bool,
    )

    raw_probability = np.asarray(
        raw_probability,
        dtype=float,
    )

    if y_pred_set.ndim != 3:

        raise ValueError(
            "Unexpected conformal prediction-set shape: "
            f"{y_pred_set.shape}"
        )

    sets = (
        y_pred_set[:, :, 0]
    )

    rows = []

    for i in range(
        len(sets)
    ):

        included = (
            np.flatnonzero(
                sets[i]
            )
            .astype(int)
            .tolist()
        )

        if included == [0]:

            conformal_set = "{0}"

            state = (
                "CERTAIN_NEGATIVE"
            )

        elif included == [1]:

            conformal_set = "{1}"

            state = (
                "CERTAIN_POSITIVE"
            )

        elif included == [
            0,
            1,
        ]:

            conformal_set = "{0,1}"

            state = (
                "AMBIGUOUS"
            )

        else:

            conformal_set = "{}"

            state = (
                "INVALID"
            )

        rows.append({
            "RAW_PROBABILITY": float(
                raw_probability[i]
            ),

            "CONFORMAL_PREDICTED_LABEL": int(
                y_pred[i]
            ),

            "CONFORMAL_SET": (
                conformal_set
            ),

            "CONFORMAL_SET_SIZE": int(
                len(included)
            ),

            "UNCERTAINTY_STATE": state,
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# EMPIRICAL COVERAGE
# =============================================================================

def coverage_flags(
    y_true: np.ndarray,
    y_pred_set: np.ndarray,
):

    sets = (
        y_pred_set[:, :, 0]
    )

    covered = (
        sets[
            np.arange(
                len(y_true)
            ),
            y_true,
        ]
    )

    return covered.astype(bool)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred_set: np.ndarray,
):

    covered = coverage_flags(
        y_true,
        y_pred_set,
    )

    set_sizes = (
        y_pred_set[:, :, 0]
        .sum(axis=1)
    )

    coverage = float(
        classification_coverage_score(
            y_true,
            y_pred_set,
        )[0]
    )

    mean_width = float(
        classification_mean_width_score(
            y_pred_set,
        )[0]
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

        "Target_Coverage": (
            CONFORMAL_CONFIDENCE_LEVEL
        ),

        "Empirical_Coverage": (
            coverage
        ),

        "Coverage_Error": (
            coverage
            - CONFORMAL_CONFIDENCE_LEVEL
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

        "Observed_Coverage_Count": int(
            covered.sum()
        ),

        "Noncovered_Count": int(
            (~covered).sum()
        ),
    }


# =============================================================================
# COVERAGE BY CYCLE
# =============================================================================

def calculate_cycle_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred_set: np.ndarray,
):

    sets = (
        y_pred_set[:, :, 0]
    )

    covered = coverage_flags(
        y_true,
        y_pred_set,
    )

    set_sizes = (
        sets.sum(axis=1)
    )

    work = pd.DataFrame({
        "CYCLE": (
            test_df["CYCLE"]
            .astype(int)
            .to_numpy()
        ),

        "Y_TRUE": y_true,

        "COVERED": covered,

        "SET_SIZE": set_sizes,
    })

    rows = []

    for cycle, group in (
        work.groupby(
            "CYCLE",
            sort=True,
        )
    ):

        rows.append({
            "CYCLE": int(
                cycle
            ),

            "N": int(
                len(group)
            ),

            "Events": int(
                group["Y_TRUE"].sum()
            ),

            "Event_Rate": float(
                group["Y_TRUE"].mean()
            ),

            "Empirical_Coverage": (
                float(
                    group["COVERED"].mean()
                )
            ),

            "Mean_Set_Size": float(
                group["SET_SIZE"].mean()
            ),
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# COVERAGE BY PATIENT
# =============================================================================

def calculate_patient_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred_set: np.ndarray,
):

    covered = coverage_flags(
        y_true,
        y_pred_set,
    )

    set_sizes = (
        y_pred_set[:, :, 0]
        .sum(axis=1)
    )

    work = pd.DataFrame({
        "USUBJID": (
            test_df["USUBJID"]
            .to_numpy()
        ),

        "Y_TRUE": y_true,

        "COVERED": covered,

        "SET_SIZE": set_sizes,
    })

    rows = []

    for patient, group in (
        work.groupby(
            "USUBJID",
            sort=False,
        )
    ):

        rows.append({
            "USUBJID": patient,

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
# UNCERTAINTY STATE SUMMARY
# =============================================================================

def uncertainty_state_summary(
    decoded: pd.DataFrame,
):

    summary = (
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
        .rename_axis(
            "Uncertainty_State"
        )
        .reset_index(
            name="Count"
        )
    )

    summary["Percent"] = (
        summary["Count"]
        / len(decoded)
        * 100
    )

    return summary


# =============================================================================
# PLOT: PREDICTION-SET STATES
# =============================================================================

def save_state_plot(
    decoded: pd.DataFrame,
    output_path: Path,
    target: str,
):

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
        figsize=(9, 5)
    )

    ax.bar(
        counts.index,
        counts.values,
    )

    ax.set_xlabel(
        "Conformal uncertainty state"
    )

    ax.set_ylabel(
        "Number of TEST observations"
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
# PLOT: COVERAGE BY CYCLE
# =============================================================================

def save_cycle_coverage_plot(
    cycle_df: pd.DataFrame,
    output_path: Path,
    target: str,
):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(
        cycle_df["CYCLE"],
        cycle_df["Empirical_Coverage"],
        marker="o",
        label="Empirical coverage",
    )

    ax.axhline(
        CONFORMAL_CONFIDENCE_LEVEL,
        linestyle="--",
        label="Target coverage",
    )

    ax.set_xlabel(
        "Treatment cycle"
    )

    ax.set_ylabel(
        "Coverage"
    )

    ax.set_ylim(
        0.0,
        1.05,
    )

    ax.set_title(
        f"Conformal Coverage by Cycle | {target}"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# =============================================================================
# RUN ONE TARGET
# =============================================================================

def evaluate_target(
    target: str,
    test_df: pd.DataFrame,
):

    print()
    print("=" * 80)
    print(
        f"CONFORMAL FINAL TEST | {target}"
    )
    print("=" * 80)

    package = load_conformal_package(
        target
    )

    model = package["model"]

    preprocessor = (
        package["preprocessor"]
    )

    conformal = (
        package["conformal"]
    )

    test_data = prepare_test_data(
        test_df=test_df,
        target=target,
        preprocessor=preprocessor,
    )

    X_test_processed = (
        test_data["X_processed"]
    )

    y_test = test_data["y"]

    print(
        f"Model version   : {MODEL_VERSION}"
    )

    print(
        f"Base model      : {BASE_MODEL_VERSION}"
    )

    print(
        f"TEST rows       : {len(y_test):,}"
    )

    print(
        f"TEST patients   : "
        f"{test_data['df']['USUBJID'].nunique():,}"
    )

    print(
        f"TEST positives  : "
        f"{int(y_test.sum()):,}"
    )

    print(
        f"Coverage target : "
        f"{CONFORMAL_CONFIDENCE_LEVEL:.2f}"
    )

    # -------------------------------------------------------------------------
    # IMPORTANT:
    #
    # We DO NOT call conformalize() here.
    #
    # The conformal object was already fitted using calibration_final.csv.
    #
    # We only apply the frozen conformal procedure to the locked TEST.
    # -------------------------------------------------------------------------

    y_pred, y_pred_set = (
        conformal.predict_set(
            X_test_processed
        )
    )

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    y_pred_set = np.asarray(
        y_pred_set,
        dtype=bool,
    )

    # -------------------------------------------------------------------------
    # Raw probability
    # -------------------------------------------------------------------------

    raw_probability = (
        model.predict_proba(
            X_test_processed
        )[:, 1]
    )

    # -------------------------------------------------------------------------
    # Decode
    # -------------------------------------------------------------------------

    decoded = decode_prediction_sets(
        y_pred=y_pred,
        y_pred_set=y_pred_set,
        raw_probability=raw_probability,
    )

    # -------------------------------------------------------------------------
    # Final TEST metrics
    # -------------------------------------------------------------------------

    metrics = calculate_metrics(
        y_true=y_test,
        y_pred_set=y_pred_set,
    )

    print()
    print(
        "LOCKED TEST CONFORMAL METRICS"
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
    # Prediction table
    # -------------------------------------------------------------------------

    prediction_df = pd.concat(
        [
            test_data["df"][
                [
                    "USUBJID",
                    "CYCLE",
                    target,
                ]
            ].reset_index(drop=True),

            decoded.reset_index(drop=True),
        ],
        axis=1,
    )

    prediction_df[
        "COVERED"
    ] = coverage_flags(
        y_test,
        y_pred_set,
    )

    # -------------------------------------------------------------------------
    # Outputs
    # -------------------------------------------------------------------------

    output_dir = (
        CONFORMAL_ROOT
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Complete TEST prediction table
    prediction_df.to_csv(
        output_dir
        / "conformal_test_predictions.csv",
        index=False,
    )

    # Overall metrics
    pd.DataFrame(
        [
            {
                "Target": target,
                "Model_Version": MODEL_VERSION,
                "Base_Model_Version": (
                    BASE_MODEL_VERSION
                ),
                **metrics,
            }
        ]
    ).to_csv(
        output_dir
        / "conformal_test_metrics.csv",
        index=False,
    )

    # Uncertainty state summary
    state_summary = (
        uncertainty_state_summary(
            decoded
        )
    )

    state_summary.to_csv(
        output_dir
        / "uncertainty_state_summary.csv",
        index=False,
    )

    # Coverage by cycle
    cycle_metrics = (
        calculate_cycle_metrics(
            test_df=test_data["df"],
            y_true=y_test,
            y_pred_set=y_pred_set,
        )
    )

    cycle_metrics.to_csv(
        output_dir
        / "coverage_by_cycle.csv",
        index=False,
    )

    # Coverage by patient
    patient_metrics = (
        calculate_patient_metrics(
            test_df=test_data["df"],
            y_true=y_test,
            y_pred_set=y_pred_set,
        )
    )

    patient_metrics.to_csv(
        output_dir
        / "coverage_by_patient.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------

    save_state_plot(
        decoded=decoded,
        output_path=(
            output_dir
            / "prediction_set_states.png"
        ),
        target=target,
    )

    save_cycle_coverage_plot(
        cycle_df=cycle_metrics,
        output_path=(
            output_dir
            / "coverage_by_cycle.png"
        ),
        target=target,
    )

    # -------------------------------------------------------------------------
    # Evaluation metadata
    # -------------------------------------------------------------------------

    evaluation_metadata = {
        "model_version": MODEL_VERSION,

        "base_model_version": (
            BASE_MODEL_VERSION
        ),

        "target": target,

        "evaluation_dataset": (
            "test_final.csv"
        ),

        "evaluation_population": (
            "rows_with_observed_next_cycle"
        ),

        "conformalization_dataset": (
            "calibration_final.csv"
        ),

        "confidence_level": (
            CONFORMAL_CONFIDENCE_LEVEL
        ),

        "test_used_for_conformal_fit": (
            False
        ),

        "conformal_object_refitted_on_test": (
            False
        ),

        "evaluation_date_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "metrics": metrics,
    }

    with open(
        output_dir
        / "evaluation_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            evaluation_metadata,
            f,
            indent=4,
        )

    print()
    print(
        f"Prediction sets saved -> "
        f"{output_dir / 'conformal_test_predictions.csv'}"
    )

    return {
        "target": target,
        "metrics": metrics,
        "predictions": prediction_df,
    }


# =============================================================================
# MAIN
# =============================================================================

def run_final_conformal_test_evaluation():

    print("=" * 80)
    print(
        "V1.1.0 FINAL CONFORMAL TEST EVALUATION"
    )
    print("=" * 80)

    test_df = load_test_dataset()

    print(
        f"TEST source rows: "
        f"{len(test_df):,}"
    )

    print(
        f"TEST patients: "
        f"{test_df['USUBJID'].nunique():,}"
    )

    results = []

    for target in TARGETS:

        result = evaluate_target(
            target=target,
            test_df=test_df,
        )

        results.append(
            result
        )

    summary = pd.DataFrame([
        {
            "Target": result["target"],
            **result["metrics"],
        }
        for result in results
    ])

    CONFORMAL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        CONFORMAL_ROOT
        / "conformal_test_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "FINAL CONFORMAL TEST SUMMARY"
    )
    print("=" * 80)

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved summary -> "
        f"{summary_path}"
    )

    print()
    print("=" * 80)
    print(
        "FINAL CONFORMAL TEST EVALUATION COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    run_final_conformal_test_evaluation()
