from __future__ import annotations

import json

import joblib

from mapie.classification import (
    SplitConformalClassifier,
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


CONFIDENCE_LEVEL = 0.90
CONFORMITY_SCORE = "lac"


def conformalize_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"CONFORMALIZATION | "
        f"{target}"
    )
    print("=" * 80)

    data = prepare_frozen_holdout(
        target=target,
        filename=(
            "calibration_observed.csv"
        ),
        dataset_name=(
            "CONFORMAL_CALIBRATION"
        ),
    )

    X = data["X_processed"]
    y = data["y"]

    package = data["package"]

    model = package["model"]

    conformal = (
        SplitConformalClassifier(
            estimator=model,
            confidence_level=(
                CONFIDENCE_LEVEL
            ),
            conformity_score=(
                CONFORMITY_SCORE
            ),
            prefit=True,
        )
    )

    conformal.conformalize(
        X,
        y,
    )

    model_dir = (
        package["model_dir"]
    )

    joblib.dump(
        conformal,
        model_dir
        / "conformal.joblib",
    )

    metadata = {
        "target": target,
        "method": (
            "SplitConformalClassifier"
        ),
        "conformity_score": (
            CONFORMITY_SCORE
        ),
        "confidence_level": (
            CONFIDENCE_LEVEL
        ),
        "base_probability_source": (
            "raw_xgboost"
        ),
        "calibration_dataset": (
            "calibration_observed.csv"
        ),
        "base_model_refitted": False,
        "test_used": False,
        "longitudinal_note": (
            "Prediction rows are repeated "
            "within patient. Standard row-level "
            "exchangeability is an approximation; "
            "coverage should be interpreted with "
            "this limitation."
        ),
    }

    output_dir = (
        REPORTS_DIR
        / "conformal"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_dir
        / "conformal_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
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
        model_metadata = (
            json.load(file)
        )

    model_metadata[
        "conformal"
    ] = metadata

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            model_metadata,
            file,
            indent=2,
        )

    print(
        f"Confidence level: "
        f"{CONFIDENCE_LEVEL:.2f}"
    )

    print(
        f"Saved -> "
        f"{model_dir / 'conformal.joblib'}"
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):
        conformalize_target(
            target
        )


if __name__ == "__main__":
    main()

