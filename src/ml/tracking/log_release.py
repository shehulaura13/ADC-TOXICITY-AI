from __future__ import annotations

import json

import mlflow

from src.utils.config import (
    MODEL_DIR,
    MODEL_VERSION,
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


EXPERIMENT_NAME = (
    "ADC_Toxicity_v1.3.0"
)


def read_json(
    path,
):

    if not path.exists():
        return {}

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def log_target(
    target: str,
):

    model_dir = (
        MODEL_DIR
        / MODEL_VERSION
        / target
        / "xgboost"
    )

    test_metrics_path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "metrics.json"
    )

    calibration_path = (
        REPORTS_DIR
        / "calibration"
        / target
        / "calibration_metrics.json"
    )

    metadata = read_json(
        model_dir
        / "metadata.json"
    )

    test_metrics = read_json(
        test_metrics_path
    )

    calibration_metrics = (
        read_json(
            calibration_path
        )
    )

    with mlflow.start_run(
        run_name=(
            f"{MODEL_VERSION}"
            f"_{target}"
        )
    ):

        mlflow.set_tags({
            "model_version":
                MODEL_VERSION,

            "endpoint":
                target,

            "data_type":
                "synthetic",

            "clinical_use":
                "false",

            "model_family":
                "xgboost",

            "release_status":
                "research_only_locked_test_evaluated",
        })

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        parameters = (
            metadata.get(
                "best_params",
                {}
            )
        )

        for key, value in (
            parameters.items()
        ):

            mlflow.log_param(
                key,
                value,
            )

        # --------------------------------------------------
        # Final TEST metrics
        # --------------------------------------------------

        for section, values in test_metrics.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"test_{section}_{key}", float(value))
            elif isinstance(values, (int, float)):
                mlflow.log_metric(f"test_{section}", float(values))

        # --------------------------------------------------
        # Calibration metadata
        # --------------------------------------------------

        method = (
            calibration_metrics
            .get(
                "selected_method"
            )
        )

        if method:

            mlflow.log_param(
                "calibration_method",
                method,
            )

        # --------------------------------------------------
        # Frozen model package
        # --------------------------------------------------

        mlflow.log_artifacts(
            str(model_dir),
            artifact_path=(
                "model_package"
            ),
        )

        # --------------------------------------------------
        # Relevant final reports
        # --------------------------------------------------

        final_report_dir = (
            REPORTS_DIR
            / "final_test"
            / target
        )

        if (
            final_report_dir
            .exists()
        ):

            mlflow.log_artifacts(
                str(
                    final_report_dir
                ),
                artifact_path=(
                    "final_test"
                ),
            )


def main():

    from src.ml.validation.release_manifest import verify_frozen_manifest
    verify_frozen_manifest()
    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        log_target(
            target
        )


if __name__ == "__main__":
    main()




