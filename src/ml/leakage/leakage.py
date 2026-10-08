"""Feature-policy and predictor leakage audit."""

from pathlib import Path

import pandas as pd

from src.utils.config import ML_DATA, DATA_QUALITY_REPORTS

from src.ml.feature_selection.policy import (
    APPROVED_PREDICTORS,
    feature_decision,
    predictor_columns,
)


def build_leakage_report(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Document approved, excluded and unreviewed columns."""

    records = []

    for column in df.columns:
        decision = feature_decision(column)

        records.append({
            "VARIABLE": column,
            "ROLE": decision.role,
            "APPROVED": decision.use_in_model,
            "REASON": decision.reason,
        })

    return pd.DataFrame(records)


def validate_model_predictors(
    X: pd.DataFrame,
) -> None:
    """Fail if X contains unexpected or missing predictors."""

    expected = list(APPROVED_PREDICTORS)

    if X.columns.tolist() != expected:
        missing = sorted(set(expected) - set(X.columns))
        unexpected = sorted(set(X.columns) - set(expected))

        raise ValueError(
            "Model predictor contract violation.\n"
            f"Missing: {missing}\n"
            f"Unexpected: {unexpected}\n"
            "Feature order must also match the approved schema."
        )

    if X.columns.duplicated().any():
        raise ValueError("Duplicate predictor columns.")


def run_leakage_audit(
    df: pd.DataFrame,
    dataset_name: str,
    output_path=None,
):
    """Audit the source dataset and its actual model predictors."""

    # The policy rejects unreviewed columns.
    predictors = predictor_columns(df)

    X = df.loc[:, predictors].copy()

    validate_model_predictors(X)

    report = build_leakage_report(df)

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(destination, index=False)

    print(
        f"{dataset_name}: predictor policy passed "
        f"({X.shape[1]} approved predictors)."
    )

    return report


def run_leakage_audit_pipeline() -> None:

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, filename in {
        "TRAIN": "train_final.csv",
        "CALIBRATION": "calibration_final.csv",
        "TEST": "test_final.csv",
    }.items():

        df = pd.read_csv(ML_DATA / filename)

        run_leakage_audit(
            df,
            dataset_name=name,
            output_path=(
                DATA_QUALITY_REPORTS
                / f"{name.lower()}_feature_audit.csv"
            ),
        )


if __name__ == "__main__":
    run_leakage_audit_pipeline()


