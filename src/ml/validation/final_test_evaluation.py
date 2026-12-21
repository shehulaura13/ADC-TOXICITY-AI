from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
)

from src.utils.config import (
    REPORTS_DIR,
    MODEL_VERSION,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.frozen_preparation import (
    prepare_frozen_holdout,
)


def classification_metrics(
    y,
    pred,
):

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        )
        .ravel()
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    return {
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            specificity
        ),
        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y,
                pred,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def conformal_metrics(
    y,
    prediction_sets,
):

    sets = np.asarray(
        prediction_sets,
        dtype=bool,
    )

    if sets.ndim == 3:
        sets = sets[:, :, 0]

    if sets.shape[1] != 2:
        raise ValueError(
            "Expected binary conformal sets."
        )

    covered = np.array([
        bool(
            sets[i, int(label)]
        )
        for i, label
        in enumerate(y)
    ])

    set_size = (
        sets.sum(axis=1)
    )

    return {
        "target_coverage": 0.90,
        "empirical_coverage": float(
            covered.mean()
        ),
        "coverage_error": float(
            covered.mean()
            - 0.90
        ),
        "mean_set_size": float(
            set_size.mean()
        ),
        "empty_set_rate": float(
            np.mean(
                set_size == 0
            )
        ),
        "singleton_rate": float(
            np.mean(
                set_size == 1
            )
        ),
        "ambiguous_rate": float(
            np.mean(
                set_size == 2
            )
        ),
    }


def decode_state(
    prediction_sets,
):

    sets = np.asarray(
        prediction_sets,
        dtype=bool,
    )

    if sets.ndim == 3:
        sets = sets[:, :, 0]

    states = []

    for row in sets:

        included = np.flatnonzero(
            row
        ).tolist()

        if included == []:
            states.append(
                "EMPTY_SET"
            )

        elif included == [0]:
            states.append(
                "CERTAIN_NEGATIVE"
            )

        elif included == [1]:
            states.append(
                "CERTAIN_POSITIVE"
            )

        elif included == [0, 1]:
            states.append(
                "AMBIGUOUS"
            )

        else:
            states.append(
                "INVALID"
            )

    return states


def evaluate_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"LOCKED TEST | {target}"
    )
    print("=" * 80)

    data = prepare_frozen_holdout(
        target=target,
        filename=(
            "test_observed.csv"
        ),
        dataset_name=(
            "LOCKED_TEST"
        ),
    )

    X = data["X_processed"]
    y = data["y"]

    package = data["package"]

    model_dir = (
        package["model_dir"]
    )

    model = package["model"]

    calibrator = joblib.load(
        model_dir
        / "calibrator.joblib"
    )

    threshold = float(
        joblib.load(
            model_dir
            / "threshold.joblib"
        )
    )

    conformal = joblib.load(
        model_dir
        / "conformal.joblib"
    )

    # --------------------------------------------------------
    # Raw model probability
    # --------------------------------------------------------

    raw_probability = (
        model.predict_proba(
            X
        )[:, 1]
    )

    # --------------------------------------------------------
    # Calibrated probability
    # --------------------------------------------------------

    calibrated_probability = (
        calibrator
        .predict_proba(X)[:, 1]
    )

    predicted_class = (
        calibrated_probability
        >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Conformal uncertainty
    # --------------------------------------------------------

    (
        conformal_prediction,
        prediction_sets,
    ) = conformal.predict_set(
        X
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {
        "model_version":
            MODEL_VERSION,
        "target":
            target,
        "rows":
            int(len(y)),
        "patients":
            int(
                data["df"][
                    "USUBJID"
                ].nunique()
            ),
        "positive_rows":
            int(y.sum()),
        "prevalence":
            float(y.mean()),
        "raw": {
            "pr_auc": float(
                average_precision_score(
                    y,
                    raw_probability,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y,
                    raw_probability,
                )
            ),
            "brier": float(
                brier_score_loss(
                    y,
                    raw_probability,
                )
            ),
            "log_loss": float(
                log_loss(
                    y,
                    raw_probability,
                    labels=[0, 1],
                )
            ),
        },
        "calibrated": {
            "pr_auc": float(
                average_precision_score(
                    y,
                    calibrated_probability,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y,
                    calibrated_probability,
                )
            ),
            "brier": float(
                brier_score_loss(
                    y,
                    calibrated_probability,
                )
            ),
            "log_loss": float(
                log_loss(
                    y,
                    calibrated_probability,
                    labels=[0, 1],
                )
            ),
        },
        "threshold": {
            "value":
                threshold,
            **classification_metrics(
                y,
                predicted_class,
            ),
        },
        "conformal": (
            conformal_metrics(
                y,
                prediction_sets,
            )
        ),
    }

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    states = decode_state(
        prediction_sets
    )

    predictions = pd.DataFrame({
        "USUBJID":
            data["df"][
                "USUBJID"
            ].to_numpy(),
        "CYCLE":
            data["df"][
                "CYCLE"
            ].to_numpy(),
        "TARGET":
            target,
        "Y_TRUE":
            y,
        "RAW_PROBABILITY":
            raw_probability,
        "CALIBRATED_PROBABILITY":
            calibrated_probability,
        "THRESHOLD":
            threshold,
        "PREDICTED_CLASS":
            predicted_class,
        "CONFORMAL_POINT_PREDICTION":
            np.asarray(
                conformal_prediction
            ).reshape(-1),
        "UNCERTAINTY_STATE":
            states,
    })

    output_dir = (
        REPORTS_DIR
        / "final_test"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        output_dir
        / "predictions.csv",
        index=False,
    )

    with open(
        output_dir
        / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    print(
        f"PR-AUC: "
        f"{metrics['calibrated']['pr_auc']:.4f}"
    )

    print(
        f"Brier: "
        f"{metrics['calibrated']['brier']:.6f}"
    )

    print(
        f"Sensitivity: "
        f"{metrics['threshold']['recall']:.4f}"
    )

    print(
        f"Specificity: "
        f"{metrics['threshold']['specificity']:.4f}"
    )

    print(
        f"Conformal coverage: "
        f"{metrics['conformal']['empirical_coverage']:.4f}"
    )

    return metrics


def main():

    summary = []

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        summary.append(
            evaluate_target(
                target
            )
        )

    output = (
        REPORTS_DIR
        / "final_test"
    )

    pd.DataFrame([
        {
            "target":
                result["target"],
            "rows":
                result["rows"],
            "positives":
                result[
                    "positive_rows"
                ],
            "pr_auc":
                result[
                    "calibrated"
                ]["pr_auc"],
            "roc_auc":
                result[
                    "calibrated"
                ]["roc_auc"],
            "brier":
                result[
                    "calibrated"
                ]["brier"],
            "log_loss":
                result[
                    "calibrated"
                ]["log_loss"],
            "threshold":
                result[
                    "threshold"
                ]["value"],
            "sensitivity":
                result[
                    "threshold"
                ]["recall"],
            "specificity":
                result[
                    "threshold"
                ]["specificity"],
            "conformal_coverage":
                result[
                    "conformal"
                ][
                    "empirical_coverage"
                ],
        }
        for result in summary
    ]).to_csv(
        output
        / "summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

