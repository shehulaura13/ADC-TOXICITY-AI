from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from src.ml.analysis._common import (
    TARGETS,
    get_model_dir,
    prepare_processed_dataset,
)

from src.utils.config import (
    MODEL_VERSION,
    ML_DATA,
    REPORTS_DIR,
)


# ============================================================
# CONFIG
# ============================================================

FINAL_TEST_REPORTS = (
    REPORTS_DIR
    / "final_test"
)

FINAL_TEST_DATA = (
    ML_DATA
    / "final_test"
)


# ============================================================
# SAFE METRICS
# ============================================================

def safe_roc_auc(
    y_true,
    probabilities,
):
    if len(np.unique(y_true)) < 2:
        return np.nan

    return float(
        roc_auc_score(
            y_true,
            probabilities,
        )
    )


def safe_pr_auc(
    y_true,
    probabilities,
):
    if np.sum(y_true) == 0:
        return np.nan

    return float(
        average_precision_score(
            y_true,
            probabilities,
        )
    )


# ============================================================
# FINAL TEST METRICS
# ============================================================

def calculate_final_test_metrics(
    y_true,
    raw_probability,
    calibrated_probability,
    threshold,
):
    """
    Calculate final locked-test metrics.

    IMPORTANT:
        - threshold comes from CALIBRATION
        - calibrator was fitted on CALIBRATION
        - TEST is only evaluated here
    """

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    raw_probability = np.asarray(
        raw_probability,
        dtype=float,
    )

    calibrated_probability = np.asarray(
        calibrated_probability,
        dtype=float,
    )

    y_pred = (
        calibrated_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    metrics = {
        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        "N": int(len(y_true)),

        "Positive": int(
            y_true.sum()
        ),

        "Prevalence": float(
            y_true.mean()
        ),

        # ----------------------------------------------------
        # Discrimination
        # ----------------------------------------------------

        "Raw_PR_AUC": safe_pr_auc(
            y_true,
            raw_probability,
        ),

        "Calibrated_PR_AUC": safe_pr_auc(
            y_true,
            calibrated_probability,
        ),

        "Raw_ROC_AUC": safe_roc_auc(
            y_true,
            raw_probability,
        ),

        "Calibrated_ROC_AUC": safe_roc_auc(
            y_true,
            calibrated_probability,
        ),

        # ----------------------------------------------------
        # Probability quality
        # ----------------------------------------------------

        "Raw_Brier": float(
            brier_score_loss(
                y_true,
                raw_probability,
            )
        ),

        "Calibrated_Brier": float(
            brier_score_loss(
                y_true,
                calibrated_probability,
            )
        ),

        "Raw_Log_Loss": float(
            log_loss(
                y_true,
                np.clip(
                    raw_probability,
                    1e-6,
                    1 - 1e-6,
                ),
                labels=[0, 1],
            )
        ),

        "Calibrated_Log_Loss": float(
            log_loss(
                y_true,
                np.clip(
                    calibrated_probability,
                    1e-6,
                    1 - 1e-6,
                ),
                labels=[0, 1],
            )
        ),

        # ----------------------------------------------------
        # Classification at SELECTED threshold
        # ----------------------------------------------------

        "Threshold": float(
            threshold
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Recall_Sensitivity": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Specificity": float(
            specificity
        ),

        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "MCC": float(
            matthews_corrcoef(
                y_true,
                y_pred,
            )
        ),

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    return metrics


# ============================================================
# ROC PLOT
# ============================================================

def save_roc_plot(
    y_true,
    raw_probability,
    calibrated_probability,
    output_path,
    target,
):
    plt.figure(
        figsize=(8, 6)
    )

    fpr_raw, tpr_raw, _ = roc_curve(
        y_true,
        raw_probability,
    )

    fpr_cal, tpr_cal, _ = roc_curve(
        y_true,
        calibrated_probability,
    )

    auc_raw = safe_roc_auc(
        y_true,
        raw_probability,
    )

    auc_cal = safe_roc_auc(
        y_true,
        calibrated_probability,
    )

    plt.plot(
        fpr_raw,
        tpr_raw,
        label=f"Raw probability (AUC={auc_raw:.3f})",
    )

    plt.plot(
        fpr_cal,
        tpr_cal,
        label=f"Calibrated probability (AUC={auc_cal:.3f})",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Chance",
    )

    plt.xlabel(
        "False positive rate"
    )

    plt.ylabel(
        "True positive rate"
    )

    plt.title(
        f"ROC Curve | {target}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PRECISION-RECALL PLOT
# ============================================================

def save_pr_plot(
    y_true,
    raw_probability,
    calibrated_probability,
    output_path,
    target,
):
    precision_raw, recall_raw, _ = (
        precision_recall_curve(
            y_true,
            raw_probability,
        )
    )

    precision_cal, recall_cal, _ = (
        precision_recall_curve(
            y_true,
            calibrated_probability,
        )
    )

    pr_raw = safe_pr_auc(
        y_true,
        raw_probability,
    )

    pr_cal = safe_pr_auc(
        y_true,
        calibrated_probability,
    )

    prevalence = y_true.mean()

    plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        recall_raw,
        precision_raw,
        label=f"Raw probability (AP={pr_raw:.3f})",
    )

    plt.plot(
        recall_cal,
        precision_cal,
        label=f"Calibrated probability (AP={pr_cal:.3f})",
    )

    plt.axhline(
        prevalence,
        linestyle="--",
        label=f"Prevalence ({prevalence:.3f})",
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        f"Precision-Recall Curve | {target}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# CALIBRATION PLOT
# ============================================================

def save_final_calibration_plot(
    y_true,
    raw_probability,
    calibrated_probability,
    output_path,
    target,
):
    fraction_raw, mean_raw = (
        calibration_curve(
            y_true,
            raw_probability,
            n_bins=10,
            strategy="quantile",
        )
    )

    fraction_cal, mean_cal = (
        calibration_curve(
            y_true,
            calibrated_probability,
            n_bins=10,
            strategy="quantile",
        )
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        mean_raw,
        fraction_raw,
        marker="o",
        label="Raw",
    )

    plt.plot(
        mean_cal,
        fraction_cal,
        marker="o",
        label="Calibrated",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.xlabel(
        "Mean predicted probability"
    )

    plt.ylabel(
        "Observed event rate"
    )

    plt.title(
        f"Final Test Calibration | {target}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

def save_probability_distribution(
    y_true,
    calibrated_probability,
    threshold,
    output_path,
    target,
):
    plt.figure(
        figsize=(8, 6)
    )

    plt.hist(
        calibrated_probability[
            y_true == 0
        ],
        bins=30,
        alpha=0.6,
        label="Observed non-event",
    )

    plt.hist(
        calibrated_probability[
            y_true == 1
        ],
        bins=30,
        alpha=0.6,
        label="Observed event",
    )

    plt.axvline(
        threshold,
        linestyle="--",
        label=f"Selected threshold ({threshold:.3f})",
    )

    plt.xlabel(
        "Calibrated predicted probability"
    )

    plt.ylabel(
        "Number of observations"
    )

    plt.title(
        f"Final Test Probability Distribution | {target}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    calibrated_probability,
    threshold,
    output_path,
    target,
):
    y_pred = (
        calibrated_probability >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(cm)

    plt.xticks(
        [0, 1],
        ["Predicted 0", "Predicted 1"],
    )

    plt.yticks(
        [0, 1],
        ["True 0", "True 1"],
    )

    plt.xlabel(
        "Prediction"
    )

    plt.ylabel(
        "Observed"
    )

    plt.title(
        f"Confusion Matrix | {target}"
    )

    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# ONE TARGET
# ============================================================

def evaluate_target(
    target: str,
):
    print()
    print("=" * 80)
    print(
        f"FINAL LOCKED TEST | {target}"
    )
    print("=" * 80)

    model_dir = get_model_dir(
        target
    )

    # --------------------------------------------------------
    # Required artifacts
    # --------------------------------------------------------

    model_path = (
        model_dir
        / "model.joblib"
    )

    calibrator_path = (
        model_dir
        / "calibrator.joblib"
    )

    threshold_path = (
        model_dir
        / "threshold.joblib"
    )

    for path in [
        model_path,
        calibrator_path,
        threshold_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required final artifact not found:\n{path}"
            )

    # --------------------------------------------------------
    # Load frozen artifacts
    # --------------------------------------------------------

    model = joblib.load(
        model_path
    )

    calibrator = joblib.load(
        calibrator_path
    )

    threshold_artifact = joblib.load(
        threshold_path
    )

    threshold = float(
        threshold_artifact[
            "threshold"
        ]
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if threshold <= 0 or threshold >= 1:
        raise ValueError(
            f"{target}: invalid threshold {threshold}"
        )

    if (
        threshold_artifact.get(
            "target"
        )
        != target
    ):
        raise ValueError(
            f"{target}: threshold artifact target mismatch."
        )

    # --------------------------------------------------------
    # Load LOCKED TEST using TRAIN-fitted preprocessing
    # --------------------------------------------------------

    data = prepare_processed_dataset(
        "test_final.csv",
        target,
        "FINAL_LOCKED_TEST",
    )

    X_test = data[
        "X_processed"
    ]

    y_test = (
        data["y"]
        .astype(int)
        .to_numpy()
    )

    test_df = data[
        "df"
    ].copy()

    # --------------------------------------------------------
    # Raw model probability
    # --------------------------------------------------------

    raw_probability = (
        model
        .predict_proba(
            X_test
        )[:, 1]
    )

    # --------------------------------------------------------
    # CALIBRATED probability
    #
    # The calibrator was fitted previously on CALIBRATION.
    #
    # Nothing is fitted here.
    # --------------------------------------------------------

    calibrated_probability = (
        calibrator
        .predict_proba(
            X_test
        )[:, 1]
    )

    # --------------------------------------------------------
    # Final classification
    #
    # Threshold was selected previously on CALIBRATION.
    # --------------------------------------------------------

    predicted_class = (
        calibrated_probability
        >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = calculate_final_test_metrics(
        y_true=y_test,
        raw_probability=raw_probability,
        calibrated_probability=calibrated_probability,
        threshold=threshold,
    )

    metrics[
        "Target"
    ] = target

    metrics[
        "Model_Version"
    ] = MODEL_VERSION

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    report_dir = (
        FINAL_TEST_REPORTS
        / target
    )

    data_dir = (
        FINAL_TEST_DATA
        / target
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Prediction table
    # --------------------------------------------------------

    required_identity = [
        "USUBJID",
        "CYCLE",
    ]

    missing_identity = [
        col
        for col in required_identity
        if col not in test_df.columns
    ]

    if missing_identity:
        raise ValueError(
            f"{target}: missing identity columns "
            f"{missing_identity}"
        )

    predictions = (
        test_df[
            [
                "USUBJID",
                "CYCLE",
                target,
            ]
        ]
        .copy()
    )

    predictions[
        "RAW_PROBABILITY"
    ] = raw_probability

    predictions[
        "CALIBRATED_PROBABILITY"
    ] = calibrated_probability

    predictions[
        "SELECTED_THRESHOLD"
    ] = threshold

    predictions[
        "PREDICTED_CLASS"
    ] = predicted_class

    predictions[
        "ERROR_TYPE"
    ] = np.select(
        [
            (
                (y_test == 1)
                & (predicted_class == 1)
            ),
            (
                (y_test == 0)
                & (predicted_class == 1)
            ),
            (
                (y_test == 0)
                & (predicted_class == 0)
            ),
            (
                (y_test == 1)
                & (predicted_class == 0)
            ),
        ],
        [
            "TP",
            "FP",
            "TN",
            "FN",
        ],
        default="UNKNOWN",
    )

    predictions[
        "THRESHOLD_DISTANCE"
    ] = np.abs(
        calibrated_probability
        - threshold
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions.to_csv(
        data_dir
        / "final_test_predictions.csv",
        index=False,
    )

    # Also save a copy under reports
    predictions.to_csv(
        report_dir
        / "final_test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame([
        metrics
    ])

    metrics_df.to_csv(
        report_dir
        / "final_test_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save JSON metadata
    # --------------------------------------------------------

    metadata = {
        "target": target,
        "model_version": MODEL_VERSION,
        "model_artifact": str(
            model_path
        ),
        "calibrator_artifact": str(
            calibrator_path
        ),
        "threshold_artifact": str(
            threshold_path
        ),
        "threshold": threshold,
        "test_dataset": "test_final.csv",
        "test_status": "LOCKED",
        "calibration_dataset": (
            "calibration_final.csv"
        ),
        "threshold_selection_dataset": (
            "CALIBRATION"
        ),
    }

    with open(
        report_dir
        / "final_test_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    save_roc_plot(
        y_test,
        raw_probability,
        calibrated_probability,
        report_dir / "roc_curve.png",
        target,
    )

    save_pr_plot(
        y_test,
        raw_probability,
        calibrated_probability,
        report_dir / "precision_recall_curve.png",
        target,
    )

    save_final_calibration_plot(
        y_test,
        raw_probability,
        calibrated_probability,
        report_dir / "calibration_curve.png",
        target,
    )

    save_probability_distribution(
        y_test,
        calibrated_probability,
        threshold,
        report_dir / "probability_distribution.png",
        target,
    )

    save_confusion_matrix(
        y_test,
        calibrated_probability,
        threshold,
        report_dir / "confusion_matrix.png",
        target,
    )

    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print(
        f"Model version       : {MODEL_VERSION}"
    )

    print(
        f"TEST rows           : {len(y_test):,}"
    )

    print(
        f"TEST positives      : {int(y_test.sum()):,}"
    )

    print(
        f"Selected threshold  : {threshold:.4f}"
    )

    print()

    for key, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{key:25s}: {value:.4f}"
            )

        else:

            print(
                f"{key:25s}: {value}"
            )

    print()

    print(
        f"Predictions -> "
        f"{data_dir / 'final_test_predictions.csv'}"
    )

    print(
        f"Reports -> "
        f"{report_dir}"
    )

    return metrics


# ============================================================
# ALL TARGETS
# ============================================================

def run_final_test_evaluation():

    print("=" * 80)
    print(
        "FINAL TEST EVALUATION | "
        "CALIBRATED PROBABILITIES + SELECTED THRESHOLDS"
    )
    print("=" * 80)

    all_metrics = []

    for target in TARGETS:

        metrics = evaluate_target(
            target
        )

        all_metrics.append(
            metrics
        )

    summary = pd.DataFrame(
        all_metrics
    )

    FINAL_TEST_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        FINAL_TEST_REPORTS
        / "final_test_summary_calibrated.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "FINAL CALIBRATED TEST SUMMARY"
    )
    print("=" * 80)

    display_columns = [
        "Target",
        "N",
        "Positive",
        "Prevalence",
        "Calibrated_PR_AUC",
        "Calibrated_ROC_AUC",
        "Calibrated_Brier",
        "Calibrated_Log_Loss",
        "Threshold",
        "Precision",
        "Recall_Sensitivity",
        "Specificity",
        "F1",
        "Balanced_Accuracy",
        "MCC",
        "TN",
        "FP",
        "FN",
        "TP",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved summary -> {summary_path}"
    )

    print()
    print("=" * 80)
    print(
        "FINAL LOCKED TEST EVALUATION COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    run_final_test_evaluation()

