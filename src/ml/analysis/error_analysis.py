from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from src.ml.analysis._common import (
    TARGETS,
    get_analysis_dir,
    get_model_dir,
)

from src.utils.config import REPORTS_DIR


# =============================================================================
# HELPERS
# =============================================================================

def load_final_test_predictions(
    target: str,
) -> pd.DataFrame:

    path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "final_test_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Final TEST prediction artifact not found:\n{path}\n\n"
            "Run final_test_evaluation.py first."
        )

    df = pd.read_csv(path)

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
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{target}: final TEST prediction artifact "
            f"is missing columns: {missing}"
        )

    return df


def load_selected_threshold(
    target: str,
) -> float:

    path = (
        get_model_dir(target)
        / "threshold.joblib"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Threshold artifact not found:\n{path}"
        )

    artifact = joblib.load(path)

    if artifact.get("target") != target:
        raise ValueError(
            f"{target}: threshold artifact target mismatch."
        )

    threshold = float(
        artifact["threshold"]
    )

    if not 0 < threshold < 1:
        raise ValueError(
            f"{target}: invalid threshold {threshold}"
        )

    return threshold


# =============================================================================
# VALIDATE FINAL PREDICTIONS
# =============================================================================

def validate_final_predictions(
    df: pd.DataFrame,
    target: str,
    threshold: float,
) -> None:

    calibrated_probability = (
        pd.to_numeric(
            df["CALIBRATED_PROBABILITY"],
            errors="raise",
        )
        .astype(float)
        .to_numpy()
    )

    predicted_class = (
        pd.to_numeric(
            df["PREDICTED_CLASS"],
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    selected_threshold = (
        pd.to_numeric(
            df["SELECTED_THRESHOLD"],
            errors="raise",
        )
        .astype(float)
        .to_numpy()
    )

    if not np.isfinite(
        calibrated_probability
    ).all():

        raise ValueError(
            f"{target}: calibrated probabilities "
            "contain NaN or infinite values."
        )

    if (
        (calibrated_probability < 0)
        | (calibrated_probability > 1)
    ).any():

        raise ValueError(
            f"{target}: calibrated probabilities "
            "must be between 0 and 1."
        )

    # Every row must carry the same selected threshold.
    if not np.allclose(
        selected_threshold,
        threshold,
    ):

        raise ValueError(
            f"{target}: SELECTED_THRESHOLD in final "
            "prediction artifact does not match "
            "threshold.joblib."
        )

    # Reconstruct classification independently.
    expected_class = (
        calibrated_probability >= threshold
    ).astype(int)

    if not np.array_equal(
        predicted_class,
        expected_class,
    ):

        raise ValueError(
            f"{target}: PREDICTED_CLASS does not match "
            "CALIBRATED_PROBABILITY + selected threshold."
        )


# =============================================================================
# ERROR TABLE
# =============================================================================

def build_error_table(
    prediction_df: pd.DataFrame,
    target: str,
) -> pd.DataFrame:

    df = prediction_df.copy()

    y_true = (
        pd.to_numeric(
            df[target],
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    y_prob = (
        pd.to_numeric(
            df["CALIBRATED_PROBABILITY"],
            errors="raise",
        )
        .astype(float)
        .to_numpy()
    )

    y_pred = (
        pd.to_numeric(
            df["PREDICTED_CLASS"],
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    threshold = float(
        df["SELECTED_THRESHOLD"].iloc[0]
    )

    df["ANALYSIS_TARGET"] = target

    df["THRESHOLD"] = threshold

    df["THRESHOLD_DISTANCE"] = np.abs(
        y_prob - threshold
    )

    # Recalculate error type from truth + final class.
    df["ERROR_TYPE"] = np.select(
        [
            (y_true == 1)
            & (y_pred == 1),

            (y_true == 0)
            & (y_pred == 1),

            (y_true == 0)
            & (y_pred == 0),

            (y_true == 1)
            & (y_pred == 0),
        ],
        [
            "TP",
            "FP",
            "TN",
            "FN",
        ],
        default="UNKNOWN",
    )

    return df


# =============================================================================
# PROBABILITY BINS
# =============================================================================

def add_probability_bins(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    bins = [
        0.0,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        1.0,
    ]

    labels = [
        "0-10%",
        "10-25%",
        "25-50%",
        "50-75%",
        "75-90%",
        "90-100%",
    ]

    result["PROBABILITY_BIN"] = pd.cut(
        result["CALIBRATED_PROBABILITY"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    return result


# =============================================================================
# ERROR SUMMARY
# =============================================================================

def error_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:

    counts = (
        df["ERROR_TYPE"]
        .value_counts()
        .reindex(
            [
                "TP",
                "FP",
                "TN",
                "FN",
            ],
            fill_value=0,
        )
    )

    return pd.DataFrame(
        {
            "Error_Type": counts.index,
            "Count": counts.values,
            "Percent": (
                counts.values
                / len(df)
                * 100
            ),
        }
    )


# =============================================================================
# PROBABILITY-BIN ANALYSIS
# =============================================================================

def probability_bin_analysis(
    df: pd.DataFrame,
    target: str,
) -> pd.DataFrame:

    rows = []

    grouped = df.groupby(
        "PROBABILITY_BIN",
        observed=False,
    )

    for probability_bin, group in grouped:

        if group.empty:
            continue

        rows.append(
            {
                "Target": target,

                "Probability_Bin": str(
                    probability_bin
                ),

                "N": int(
                    len(group)
                ),

                "Observed_Event_Rate": float(
                    group[target].mean()
                ),

                "Mean_Calibrated_Probability": float(
                    group[
                        "CALIBRATED_PROBABILITY"
                    ].mean()
                ),

                "FP_Rate": float(
                    (
                        group["ERROR_TYPE"]
                        == "FP"
                    ).mean()
                ),

                "FN_Rate": float(
                    (
                        group["ERROR_TYPE"]
                        == "FN"
                    ).mean()
                ),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

def save_confusion_matrix(
    df: pd.DataFrame,
    target: str,
    output_path: Path,
) -> None:

    cm = confusion_matrix(
        df[target].astype(int),
        df["PREDICTED_CLASS"].astype(int),
        labels=[0, 1],
    )

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ax.imshow(cm)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        [
            "Predicted 0",
            "Predicted 1",
        ]
    )

    ax.set_yticklabels(
        [
            "True 0",
            "True 1",
        ]
    )

    ax.set_xlabel(
        "Prediction"
    )

    ax.set_ylabel(
        "True Label"
    )

    ax.set_title(
        f"Final TEST Confusion Matrix — {target}"
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =============================================================================
# RUN
# =============================================================================

def run_error_analysis(
    target: str,
) -> pd.DataFrame:

    if target not in TARGETS:
        raise ValueError(
            f"Unknown target: {target}"
        )

    prediction_df = (
        load_final_test_predictions(
            target
        )
    )

    threshold = (
        load_selected_threshold(
            target
        )
    )

    validate_final_predictions(
        prediction_df,
        target,
        threshold,
    )

    errors = build_error_table(
        prediction_df,
        target,
    )

    errors = add_probability_bins(
        errors
    )

    output_dir = get_analysis_dir(
        "error_analysis",
        target,
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    summary = error_summary(
        errors
    )

    summary.to_csv(
        output_dir
        / "error_summary.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Probability bins
    # -------------------------------------------------------------------------

    probability_analysis = (
        probability_bin_analysis(
            errors,
            target,
        )
    )

    probability_analysis.to_csv(
        output_dir
        / "probability_bin_analysis.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Complete table
    # -------------------------------------------------------------------------

    errors.to_csv(
        output_dir
        / "all_predictions_errors.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # False positives
    # -------------------------------------------------------------------------

    errors.loc[
        errors["ERROR_TYPE"] == "FP"
    ].sort_values(
        "CALIBRATED_PROBABILITY",
        ascending=False,
    ).to_csv(
        output_dir
        / "false_positives.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # False negatives
    # -------------------------------------------------------------------------

    errors.loc[
        errors["ERROR_TYPE"] == "FN"
    ].sort_values(
        "CALIBRATED_PROBABILITY",
        ascending=False,
    ).to_csv(
        output_dir
        / "false_negatives.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Borderline errors
    # -------------------------------------------------------------------------

    errors.loc[
        errors["ERROR_TYPE"].isin(
            [
                "FP",
                "FN",
            ]
        )
    ].sort_values(
        "THRESHOLD_DISTANCE",
        ascending=True,
    ).to_csv(
        output_dir
        / "borderline_errors.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Confusion matrix
    # -------------------------------------------------------------------------

    save_confusion_matrix(
        errors,
        target,
        output_dir
        / "confusion_matrix.png",
    )

    print()
    print("=" * 80)
    print(
        f"FINAL TEST ERROR ANALYSIS | {target}"
    )
    print("=" * 80)

    print(
        f"Rows      : {len(errors):,}"
    )

    print(
        f"Threshold : {threshold:.4f}"
    )

    print()

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved -> {output_dir}"
    )

    return errors


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print(
        "LOCKED TEST ERROR ANALYSIS"
    )
    print("=" * 80)

    for target in TARGETS:

        run_error_analysis(
            target
        )


if __name__ == "__main__":
    main()
