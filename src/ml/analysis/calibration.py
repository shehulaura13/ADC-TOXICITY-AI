from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import (
    calibration_curve,
    CalibratedClassifierCV,
)
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.ml.analysis._common import (
    TARGETS,
    MODEL_VERSION,
    get_model_dir,
    prepare_processed_dataset,
)

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
)


CAL_ROOT = (
    REPORTS_DIR
    / "calibration"
)


def safe_auc(
    y,
    p,
):

    if len(np.unique(y)) < 2:
        return np.nan

    return float(
        roc_auc_score(
            y,
            p,
        )
    )


def safe_pr_auc(
    y,
    p,
):

    if y.sum() == 0:
        return np.nan

    return float(
        average_precision_score(
            y,
            p,
        )
    )


def calibration_metrics(
    y,
    p,
):

    return {
        "N": len(y),
        "Events": int(y.sum()),
        "Prevalence": float(y.mean()),
        "Brier": float(
            brier_score_loss(
                y,
                p,
            )
        ),
        "Log_Loss": float(
            log_loss(
                y,
                np.clip(
                    p,
                    1e-6,
                    1 - 1e-6,
                ),
                labels=[0, 1],
            )
        ),
        "ROC_AUC": safe_auc(
            y,
            p,
        ),
        "PR_AUC": safe_pr_auc(
            y,
            p,
        ),
    }


def expected_calibration_error(
    y,
    p,
    n_bins=10,
):

    bins = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    bin_ids = np.digitize(
        p,
        bins[1:-1],
        right=True,
    )

    ece = 0.0

    for b in range(
        n_bins
    ):

        mask = (
            bin_ids == b
        )

        if not mask.any():
            continue

        observed = (
            y[mask].mean()
        )

        predicted = (
            p[mask].mean()
        )

        ece += (
            mask.mean()
            * abs(
                observed
                - predicted
            )
        )

    return float(ece)


def fit_final_calibrator(
    target: str,
):

    data = prepare_processed_dataset(
        "calibration_final.csv",
        target,
        "CALIBRATION",
    )

    model = data["model"]
    X_cal = data["X_processed"]
    y_cal = (
        data["y"]
        .to_numpy()
        .astype(int)
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # model is already frozen from TRAIN.
    # FrozenEstimator prevents refitting it.
    # --------------------------------------------------------

    calibrator = (
        CalibratedClassifierCV(
            estimator=FrozenEstimator(
                model
            ),
            method="sigmoid",
        )
    )

    calibrator.fit(
        X_cal,
        y_cal,
    )

    return (
        calibrator,
        data,
    )


def run_calibration(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"CALIBRATION | {target}"
    )
    print("=" * 80)

    calibrator, cal_data = (
        fit_final_calibrator(
            target
        )
    )

    y_cal = (
        cal_data["y"]
        .to_numpy()
        .astype(int)
    )

    raw_probability = (
        cal_data["model"]
        .predict_proba(
            cal_data["X_processed"]
        )[:, 1]
    )

    calibrated_probability = (
        calibrator
        .predict_proba(
            cal_data["X_processed"]
        )[:, 1]
    )

    # --------------------------------------------------------
    # Calibration-set diagnostics
    #
    # These are descriptive, not the final unbiased estimate.
    # --------------------------------------------------------

    raw_metrics = calibration_metrics(
        y_cal,
        raw_probability,
    )

    calibrated_metrics = (
        calibration_metrics(
            y_cal,
            calibrated_probability,
        )
    )

    raw_metrics["ECE"] = (
        expected_calibration_error(
            y_cal,
            raw_probability,
        )
    )

    calibrated_metrics["ECE"] = (
        expected_calibration_error(
            y_cal,
            calibrated_probability,
        )
    )

    summary = pd.DataFrame([
        {
            "Stage": "Before",
            **raw_metrics,
        },
        {
            "Stage": "After",
            **calibrated_metrics,
        },
    ])

    output_dir = (
        CAL_ROOT / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        output_dir
        / "calibration_summary.csv",
        index=False,
    )

    pd.DataFrame({
        "USUBJID": cal_data["df"][
            "USUBJID"
        ].to_numpy(),
        "CYCLE": cal_data["df"][
            "CYCLE"
        ].to_numpy(),
        "Y_TRUE": y_cal,
        "RAW_PROBABILITY": raw_probability,
        "CALIBRATED_PROBABILITY": (
            calibrated_probability
        ),
    }).to_csv(
        output_dir
        / "calibration_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Reliability diagram
    # --------------------------------------------------------

    frac_raw, mean_raw = (
        calibration_curve(
            y_cal,
            raw_probability,
            n_bins=10,
            strategy="quantile",
        )
    )

    frac_cal, mean_cal = (
        calibration_curve(
            y_cal,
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
        frac_raw,
        marker="o",
        label="Before",
    )

    plt.plot(
        mean_cal,
        frac_cal,
        marker="o",
        label="After sigmoid calibration",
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
        f"Calibration | {target}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "calibration_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Save calibrator beside final model
    # --------------------------------------------------------

    model_dir = get_model_dir(
        target
    )

    joblib.dump(
        calibrator,
        model_dir
        / "calibrator.joblib",
    )

    print(
        f"Saved calibrator -> "
        f"{model_dir / 'calibrator.joblib'}"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    return calibrator


def main():

    for target in TARGETS:

        run_calibration(
            target
        )


if __name__ == "__main__":
    main()

