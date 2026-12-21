from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
)

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.frozen_preparation import (
    prepare_frozen_holdout,
)


MIN_SENSITIVITY = 0.85


def calculate_threshold_metrics(
    y,
    probability,
    threshold,
):

    pred = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        )
        .ravel()
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    return {
        "threshold": float(
            threshold
        ),
        "sensitivity": float(
            sensitivity
        ),
        "specificity": float(
            specificity
        ),
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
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


def select_threshold(
    y,
    probability,
):

    thresholds = np.unique(
        np.concatenate([
            [0.0],
            probability,
            [1.0],
        ])
    )

    rows = [
        calculate_threshold_metrics(
            y,
            probability,
            threshold,
        )
        for threshold in thresholds
    ]

    table = pd.DataFrame(
        rows
    )

    eligible = table[
        table["sensitivity"]
        >= MIN_SENSITIVITY
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No threshold meets "
            "sensitivity requirement."
        )

    # Highest specificity first.
    # Precision breaks ties.
    # Higher threshold breaks final ties.
    selected = (
        eligible
        .sort_values(
            [
                "specificity",
                "precision",
                "threshold",
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .iloc[0]
    )

    return (
        float(
            selected[
                "threshold"
            ]
        ),
        table,
        selected.to_dict(),
    )


def run_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"THRESHOLD SELECTION | "
        f"{target}"
    )
    print("=" * 80)

    data = prepare_frozen_holdout(
        target=target,
        filename=(
            "calibration_observed.csv"
        ),
        dataset_name=(
            "THRESHOLD_CALIBRATION"
        ),
    )

    X = data["X_processed"]
    y = data["y"]
    package = data["package"]

    calibrator_path = (
        package["model_dir"]
        / "calibrator.joblib"
    )

    calibrator = joblib.load(
        calibrator_path
    )

    probability = (
        calibrator
        .predict_proba(X)[:, 1]
    )

    (
        threshold,
        table,
        selected_metrics,
    ) = select_threshold(
        y,
        probability,
    )

    model_dir = (
        package["model_dir"]
    )

    joblib.dump(
        threshold,
        model_dir
        / "threshold.joblib",
    )

    output_dir = (
        REPORTS_DIR
        / "threshold"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    table.to_csv(
        output_dir
        / "threshold_search.csv",
        index=False,
    )

    result = {
        "target": target,
        "criterion": (
            "maximize specificity "
            "subject to sensitivity "
            f">= {MIN_SENSITIVITY}"
        ),
        "selected_threshold":
            threshold,
        "selected_metrics":
            selected_metrics,
    }

    with open(
        output_dir
        / "threshold_selection.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )

    metadata_path = (
        model_dir
        / "metadata.json"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    metadata["threshold"] = result

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        f"Selected threshold: "
        f"{threshold:.6f}"
    )

    print(
        f"Sensitivity: "
        f"{selected_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity: "
        f"{selected_metrics['specificity']:.4f}"
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):
        run_target(target)


if __name__ == "__main__":
    main()


