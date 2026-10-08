from __future__ import annotations

import json
import subprocess
from pathlib import Path

import mlflow
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_VERSION = "v1.2.0"

MODELS_DIR = PROJECT_ROOT / "models" / MODEL_VERSION
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data" / "ml"

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

EXPERIMENT_NAME = "ADC_Risk_Copilot"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB.resolve().as_posix()}"



def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
    except Exception:
        return "UNKNOWN"


def log_file_if_exists(
    path: Path,
    artifact_path: str,
) -> None:

    if path.exists():
        mlflow.log_artifact(
            str(path),
            artifact_path=artifact_path,
        )


def log_directory_if_exists(
    path: Path,
    artifact_path: str,
) -> None:

    if path.exists():
        mlflow.log_artifacts(
            str(path),
            artifact_path=artifact_path,
        )


def load_metrics() -> pd.DataFrame:
    path = (
        REPORTS_DIR
        / "final_test"
        / "final_test_summary_calibrated.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def log_endpoint(
    target: str,
    metrics_df: pd.DataFrame,
) -> None:

    model_dir = (
        MODELS_DIR
        / target
        / "xgboost"
    )

    if not model_dir.exists():
        raise FileNotFoundError(model_dir)

    mlflow.start_run(
        run_name=f"{MODEL_VERSION}_{target}",
        nested=True,
    )

    try:

        mlflow.set_tags({
            "model_version": MODEL_VERSION,
            "target": target,
            "model_type": "XGBoost",
            "project": "ADC Toxicity Risk Copilot",
            "clinical_use": "decision_support_only",
            "git_commit": git_commit(),
        })

        row = metrics_df[
            metrics_df["Target"] == target
        ]

        if not row.empty:

            record = row.iloc[0]

            for metric in [
                "Calibrated_PR_AUC",
                "Calibrated_ROC_AUC",
                "Calibrated_Brier",
                "Calibrated_Log_Loss",
                "Precision",
                "Recall_Sensitivity",
                "Specificity",
                "F1",
                "Balanced_Accuracy",
                "MCC",
            ]:

                if metric in record.index:
                    value = record[metric]

                    if pd.notna(value):
                        mlflow.log_metric(
                            metric.lower(),
                            float(value),
                        )

            if "Threshold" in record.index:
                mlflow.log_param(
                    "threshold",
                    float(record["Threshold"]),
                )

        # Complete endpoint artifact package.
        log_directory_if_exists(
            model_dir,
            f"endpoint/{target}",
        )

        # Final-test report.
        log_directory_if_exists(
            REPORTS_DIR / "final_test" / target,
            f"reports/final_test/{target}",
        )

        # Conformal report.
        log_directory_if_exists(
            REPORTS_DIR / "conformal" / target,
            f"reports/conformal/{target}",
        )

        # Analysis reports.
        for analysis_name in [
            "feature_importance",
            "shap",
            "error_analysis",
            "subgroups",
        ]:

            log_directory_if_exists(
                REPORTS_DIR
                / "analysis"
                / analysis_name
                / target,
                f"reports/analysis/{analysis_name}/{target}",
            )

    finally:
        mlflow.end_run()


def main() -> None:

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    metrics_df = load_metrics()

    with mlflow.start_run(
        run_name=MODEL_VERSION,
    ):

        mlflow.set_tags({
            "project": "ADC Toxicity Risk Copilot",
            "model_version": MODEL_VERSION,
            "release_status": "candidate",
            "git_commit": git_commit(),
        })

        mlflow.log_param(
            "model_version",
            MODEL_VERSION,
        )

        mlflow.log_param(
            "n_endpoints",
            len(TARGETS),
        )

        mlflow.log_param(
            "train_rows",
            11428,
        )

        mlflow.log_param(
            "calibration_rows",
            2523,
        )

        mlflow.log_param(
            "test_rows",
            2465,
        )

        mlflow.log_param(
            "test_patients",
            150,
        )

        log_file_if_exists(
            REPORTS_DIR
            / "final_test"
            / "final_test_summary_calibrated.csv",
            "reports/final_test",
        )

        log_file_if_exists(
            REPORTS_DIR
            / "conformal"
            / "conformal_test_summary.csv",
            "reports/conformal",
        )

        log_file_if_exists(
            REPORTS_DIR
            / "risk_copilot"
            / "full_validation_summary.json",
            "reports/risk_copilot",
        )

        log_file_if_exists(
            REPORTS_DIR
            / "risk_copilot"
            / "endpoint_validation_summary.csv",
            "reports/risk_copilot",
        )

        log_file_if_exists(
            REPORTS_DIR
            / "risk_copilot"
            / "full_validation_patient_example.json",
            "reports/risk_copilot",
        )

        # Whole model package.
        for target in TARGETS:
            log_directory_if_exists(
                MODELS_DIR / target,
                f"models/{target}",
            )

        # Full project-level validation artifacts.
        log_directory_if_exists(
            REPORTS_DIR / "analysis",
            "reports/analysis",
        )

        log_directory_if_exists(
            REPORTS_DIR / "fda",
            "reports/fda",
        )

        print(
            f"MLflow run logged for {MODEL_VERSION}"
        )

    # Separate endpoint runs.
    for target in TARGETS:

        print(
            f"Logging endpoint: {target}"
        )

        log_endpoint(
            target,
            metrics_df,
        )

    print()
    print("=" * 80)
    print("MLFLOW LOGGING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

