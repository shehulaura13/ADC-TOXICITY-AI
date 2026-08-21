from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml.analysis._common import (
    TARGETS,
    get_analysis_dir,
    get_model_dir,
)

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
)


THRESHOLD_ROOT = (
    REPORTS_DIR
    / "threshold"
)


# ============================================================
# THRESHOLD METRICS
# ============================================================

def threshold_metrics(
    y,
    probability,
    threshold,
):

    y_pred = (
        probability >= threshold
    ).astype(int)

    return {
        "Threshold": float(
            threshold
        ),

        "Precision": float(
            precision_score(
                y,
                y_pred,
                zero_division=0,
            )
        ),

        "Recall": float(
            recall_score(
                y,
                y_pred,
                zero_division=0,
            )
        ),

        "F1": float(
            f1_score(
                y,
                y_pred,
                zero_division=0,
            )
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y,
                y_pred,
            )
        ),

        "Predicted_Positive_Rate": (
            float(y_pred.mean())
        ),
    }


# ============================================================
# F2
# ============================================================

def calculate_fbeta(
    precision,
    recall,
    beta=2.0,
):

    if (
        precision == 0
        and recall == 0
    ):

        return 0.0

    beta_squared = (
        beta ** 2
    )

    denominator = (
        beta_squared
        * precision
        + recall
    )

    if denominator == 0:
        return 0.0

    return float(
        (
            1 + beta_squared
        )
        * precision
        * recall
        / denominator
    )


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_threshold(
    y,
    probability,
    beta=2.0,
):

    rows = []

    thresholds = np.linspace(
        0.01,
        0.99,
        197,
    )

    for threshold in thresholds:

        metrics = threshold_metrics(
            y,
            probability,
            threshold,
        )

        metrics["F2"] = (
            calculate_fbeta(
                metrics["Precision"],
                metrics["Recall"],
                beta,
            )
        )

        rows.append(
            metrics
        )

    curve = pd.DataFrame(
        rows
    )

    # --------------------------------------------------------
    # Development criterion:
    # maximize F2, which weights recall more heavily.
    #
    # This is NOT being claimed as the final clinical utility
    # function. We will document it as a development criterion.
    # --------------------------------------------------------

    best = (
        curve.sort_values(
            [
                "F2",
                "Recall",
            ],
            ascending=False,
        )
        .iloc[0]
    )

    return (
        float(
            best["Threshold"]
        ),
        curve,
    )


# ============================================================
# RUN
# ============================================================

def run_threshold_selection(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"THRESHOLD SELECTION | {target}"
    )
    print("=" * 80)

    calibration_path = (
        REPORTS_DIR
        / "calibration"
        / target
        / "calibration_predictions.csv"
    )

    if not calibration_path.exists():

        raise FileNotFoundError(
            f"Run calibration first:\n"
            f"{calibration_path}"
        )

    calibration_df = pd.read_csv(
        calibration_path
    )

    y = (
        calibration_df["Y_TRUE"]
        .astype(int)
        .to_numpy()
    )

    probability = (
        calibration_df[
            "CALIBRATED_PROBABILITY"
        ]
        .astype(float)
        .to_numpy()
    )

    threshold, curve = (
        find_threshold(
            y,
            probability,
            beta=2.0,
        )
    )

    output_dir = (
        THRESHOLD_ROOT
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    curve.to_csv(
        output_dir
        / "threshold_curve.csv",
        index=False,
    )

    selected = pd.DataFrame([
        {
            "Target": target,
            "Threshold": threshold,
            "Objective": "F2",
            "Beta": 2.0,
            "Selection_Dataset": (
                "CALIBRATION"
            ),
            "N": len(y),
            "Events": int(y.sum()),
        }
    ])

    selected.to_csv(
        output_dir
        / "selected_threshold.csv",
        index=False,
    )

    threshold_artifact = {
        "target": target,
        "threshold": threshold,
        "objective": "F2",
        "beta": 2.0,
        "selection_dataset": (
            "calibration"
        ),
    }

    model_dir = get_model_dir(
        target
    )

    joblib.dump(
        threshold_artifact,
        model_dir
        / "threshold.joblib",
    )

    print(
        f"Selected threshold: "
        f"{threshold:.4f}"
    )

    print(
        f"Saved -> "
        f"{model_dir / 'threshold.joblib'}"
    )

    return threshold


def evaluate_selected_threshold_on_test(
    target: str,
):

    threshold_path = (
        get_model_dir(target)
        / "threshold.joblib"
    )

    calibrator_path = (
        get_model_dir(target)
        / "calibrator.joblib"
    )

    if not threshold_path.exists():

        raise FileNotFoundError(
            f"Threshold artifact not found:\n"
            f"{threshold_path}"
        )

    if not calibrator_path.exists():

        raise FileNotFoundError(
            f"Calibrator artifact not found:\n"
            f"{calibrator_path}"
        )

    threshold_artifact = (
        joblib.load(
            threshold_path
        )
    )

    threshold = float(
        threshold_artifact[
            "threshold"
        ]
    )

    calibrator = joblib.load(
        calibrator_path
    )

    # --------------------------------------------------------
    # Load TEST using the frozen TRAIN-fitted preprocessor
    # --------------------------------------------------------

    from src.ml.analysis._common import (
        prepare_processed_dataset,
    )

    data = prepare_processed_dataset(
        "test_final.csv",
        target,
        "TEST_THRESHOLD_EVALUATION",
    )

    calibrated_probability = (
        calibrator
        .predict_proba(
            data["X_processed"]
        )[:, 1]
    )

    y_test = (
        data["y"]
        .astype(int)
        .to_numpy()
    )

    metrics = threshold_metrics(
        y_test,
        calibrated_probability,
        threshold,
    )

    metrics.update({
        "Target": target,
        "N": len(y_test),
        "Events": int(y_test.sum()),
    })

    output_dir = (
        THRESHOLD_ROOT
        / target
    )

    pd.DataFrame([
        metrics
    ]).to_csv(
        output_dir
        / "selected_threshold_test_metrics.csv",
        index=False,
    )

    predictions = (
        data["df"]
        [
            [
                "USUBJID",
                "CYCLE",
                target,
            ]
        ]
        .copy()
    )

    predictions[
        "CALIBRATED_PROBABILITY"
    ] = calibrated_probability

    predictions[
        "PREDICTED_CLASS"
    ] = (
        calibrated_probability
        >= threshold
    ).astype(int)

    predictions.to_csv(
        output_dir
        / "selected_threshold_test_predictions.csv",
        index=False,
    )

    print()
    print(
        f"{target} TEST after "
        f"calibration + selected threshold"
    )

    for key, value in metrics.items():

        print(
            f"{key:25s}: {value}"
        )

    return metrics


def main():

    for target in TARGETS:

        run_threshold_selection(
            target
        )


if __name__ == "__main__":
    main()

