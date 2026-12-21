from __future__ import annotations

import json

import joblib
import pandas as pd

from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve,
)
from sklearn.frozen import (
    FrozenEstimator,
)
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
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


METHOD = "sigmoid"





# ============================================================
# PROBABILITY METRICS
# ============================================================

def probability_metrics(
    y,
    probability,
) -> dict[str, float]:

    return {
        "brier": float(
            brier_score_loss(
                y,
                probability,
            )
        ),
        "log_loss": float(
            log_loss(
                y,
                probability,
                labels=[0, 1],
            )
        ),
    }


# ============================================================
# SELECT FINAL CALIBRATION METHOD
# ============================================================
def choose_calibration_method(
    model,
    raw_probability,
    sigmoid_calibrator,
    sigmoid_probability,
    before_metrics,
    after_metrics,
):
    """
    Keep sigmoid only if it improves BOTH:
        - Brier score
        - log loss

    Otherwise retain the frozen XGBoost model and use
    its raw probability directly.
    """

    sigmoid_improves = (
        after_metrics["brier"]
        <= before_metrics["brier"]
        and
        after_metrics["log_loss"]
        <= before_metrics["log_loss"]
    )

    if sigmoid_improves:

        return {
            "calibrator":
                sigmoid_calibrator,

            "method":
                "sigmoid",

            "probability":
                sigmoid_probability,
        }

    return {
        "calibrator":
            model,

        "method":
            "identity_raw_probability",

        "probability":
            raw_probability,
    }



# ============================================================
# CALIBRATE ONE TARGET
# ============================================================

def calibrate_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"PROBABILITY CALIBRATION | "
        f"{target}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Load frozen TRAIN-fitted model package
    # and prepare CAL using frozen TRAIN transformations.
    # --------------------------------------------------------

    data = prepare_frozen_holdout(
        target=target,
        filename=(
            "calibration_observed.csv"
        ),
        dataset_name="CALIBRATION",
    )

    X = data["X_processed"]
    y = data["y"]

    package = data["package"]

    model = package["model"]

    model_dir = (
        package["model_dir"]
    )

    # --------------------------------------------------------
    # Raw base-model probabilities
    # --------------------------------------------------------

    raw_probability = (
        model
        .predict_proba(X)[:, 1]
    )

    before_metrics = (
        probability_metrics(
            y,
            raw_probability,
        )
    )

    # --------------------------------------------------------
    # Fit sigmoid / Platt calibration
    #
    # FrozenEstimator prevents refitting the XGBoost model.
    # Only the calibration layer learns from CAL.
    # --------------------------------------------------------

    sigmoid_calibrator = (
        CalibratedClassifierCV(
            estimator=(
                FrozenEstimator(
                    model
                )
            ),
            method=METHOD,
        )
    )

    sigmoid_calibrator.fit(
        X,
        y,
    )

    sigmoid_probability = (
        sigmoid_calibrator
        .predict_proba(X)[:, 1]
    )

    after_metrics = (
        probability_metrics(
            y,
            sigmoid_probability,
        )
    )

    # --------------------------------------------------------
    # Choose final probability layer
    # --------------------------------------------------------

    selected = (
        choose_calibration_method(
            model=model,
            raw_probability=(
                raw_probability
            ),
            sigmoid_calibrator=(
                sigmoid_calibrator
            ),
            sigmoid_probability=(
                sigmoid_probability
            ),
            before_metrics=(
                before_metrics
            ),
            after_metrics=(
                after_metrics
            ),
        )
    )

    final_calibrator = (
        selected["calibrator"]
    )

    final_method = (
        selected["method"]
    )

    final_probability = (
        selected["probability"]
    )

    final_metrics = (
        probability_metrics(
            y,
            final_probability,
        )
    )

    # --------------------------------------------------------
    # Save selected calibrator
    # --------------------------------------------------------

    joblib.dump(
        final_calibrator,
        model_dir
        / "calibrator.joblib",
    )

    # --------------------------------------------------------
    # Report directory
    # --------------------------------------------------------

    output_dir = (
        REPORTS_DIR
        / "calibration"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save CAL predictions
    # --------------------------------------------------------

    pd.DataFrame({
        "USUBJID":
            data["df"][
                "USUBJID"
            ].to_numpy(),

        "CYCLE":
            data["df"][
                "CYCLE"
            ].to_numpy(),

        "Y_TRUE":
            y,

        "RAW_PROBABILITY":
            raw_probability,

        "SIGMOID_PROBABILITY":
            sigmoid_probability,

        "FINAL_PROBABILITY":
            final_probability,

        "SELECTED_METHOD":
            final_method,
    }).to_csv(
        output_dir
        / "calibration_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Calibration curve for the SELECTED final probability
    # --------------------------------------------------------

    prob_true, prob_pred = (
        calibration_curve(
            y,
            final_probability,
            n_bins=10,
            strategy="quantile",
        )
    )

    pd.DataFrame({
        "MEAN_PREDICTED_PROBABILITY":
            prob_pred,

        "OBSERVED_EVENT_RATE":
            prob_true,
    }).to_csv(
        output_dir
        / "calibration_curve.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metrics / decision report
    # --------------------------------------------------------

    metrics = {
        "target":
            target,

        "candidate_method":
            METHOD,

        "selected_method":
            final_method,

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

        "raw_probability_metrics":
            before_metrics,

        "sigmoid_probability_metrics":
            after_metrics,

        "final_probability_metrics":
            final_metrics,

        "selection_rule": (
            "Use sigmoid only when both "
            "Brier score and log loss are "
            "not worse than raw XGBoost "
            "probabilities on CAL."
        ),

        "test_used":
            False,
    }

    with open(
        output_dir
        / "calibration_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Update model metadata
    # --------------------------------------------------------

    metadata_path = (
        model_dir
        / "metadata.json"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(
            file
        )

    metadata[
        "calibration"
    ] = {
        "candidate_method":
            METHOD,

        "selected_method":
            final_method,

        "dataset":
            "calibration_observed.csv",

        "artifact":
            "calibrator.joblib",

        "raw_probability_metrics":
            before_metrics,

        "sigmoid_probability_metrics":
            after_metrics,

        "final_probability_metrics":
            final_metrics,

        "selection_rule": (
            "Sigmoid retained only if both "
            "Brier score and log loss improve "
            "or remain equal on CAL."
        ),

        "test_used":
            False,
    }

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

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print(
        f"Raw Brier       : "
        f"{before_metrics['brier']:.6f}"
    )

    print(
        f"Sigmoid Brier   : "
        f"{after_metrics['brier']:.6f}"
    )

    print(
        f"Raw Log Loss    : "
        f"{before_metrics['log_loss']:.6f}"
    )

    print(
        f"Sigmoid Log Loss: "
        f"{after_metrics['log_loss']:.6f}"
    )

    print(
        f"Selected method : "
        f"{final_method}"
    )

    print(
        f"Final Brier     : "
        f"{final_metrics['brier']:.6f}"
    )

    print(
        f"Final Log Loss  : "
        f"{final_metrics['log_loss']:.6f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        calibrate_target(
            target
        )


if __name__ == "__main__":
    main()

