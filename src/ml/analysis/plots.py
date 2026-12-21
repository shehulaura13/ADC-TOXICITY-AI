from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import (
    calibration_curve,
)

from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


def load_predictions(
    target: str,
):

    path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return pd.read_csv(path)


def save_pr_curve(
    df,
    target,
    output_dir,
):

    y = df["Y_TRUE"]

    probability = (
        df[
            "CALIBRATED_PROBABILITY"
        ]
    )

    precision, recall, _ = (
        precision_recall_curve(
            y,
            probability,
        )
    )

    score = (
        average_precision_score(
            y,
            probability,
        )
    )

    plt.figure(
        figsize=(7, 6)
    )

    plt.plot(
        recall,
        precision,
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        f"{target} — Precision–Recall "
        f"(AP={score:.3f})"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_roc_curve(
    df,
    target,
    output_dir,
):

    y = df["Y_TRUE"]

    probability = (
        df[
            "CALIBRATED_PROBABILITY"
        ]
    )

    fpr, tpr, _ = (
        roc_curve(
            y,
            probability,
        )
    )

    score = (
        roc_auc_score(
            y,
            probability,
        )
    )

    plt.figure(
        figsize=(7, 6)
    )

    plt.plot(
        fpr,
        tpr,
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        f"{target} — ROC "
        f"(AUC={score:.3f})"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_calibration_plot(
    df,
    target,
    output_dir,
):

    y = df["Y_TRUE"]

    probability = (
        df[
            "CALIBRATED_PROBABILITY"
        ]
    )

    observed, predicted = (
        calibration_curve(
            y,
            probability,
            n_bins=10,
            strategy="quantile",
        )
    )

    plt.figure(
        figsize=(7, 6)
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    plt.xlabel(
        "Mean predicted probability"
    )

    plt.ylabel(
        "Observed event rate"
    )

    plt.title(
        f"{target} — Calibration"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "calibration_plot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_confusion_matrix(
    df,
    target,
    output_dir,
):

    cm = confusion_matrix(
        df["Y_TRUE"],
        df["PREDICTED_CLASS"],
        labels=[0, 1],
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(
        cm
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

    plt.xticks(
        [0, 1],
        ["Predicted 0", "Predicted 1"],
    )

    plt.yticks(
        [0, 1],
        ["Actual 0", "Actual 1"],
    )

    plt.title(
        f"{target} — Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def run_target(
    target: str,
):

    df = load_predictions(
        target
    )

    output_dir = (
        REPORTS_DIR
        / "analysis"
        / "plots"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_pr_curve(
        df,
        target,
        output_dir,
    )

    save_roc_curve(
        df,
        target,
        output_dir,
    )

    save_calibration_plot(
        df,
        target,
        output_dir,
    )

    save_confusion_matrix(
        df,
        target,
        output_dir,
    )

    print(
        f"{target}: plots saved -> "
        f"{output_dir}"
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        run_target(
            target
        )


if __name__ == "__main__":
    main()
