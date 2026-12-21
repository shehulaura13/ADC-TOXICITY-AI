"""Model-development entry point.

TRAIN only.
No calibration and no TEST evaluation occur here.
"""

from __future__ import annotations

import json

import pandas as pd

from src.utils.config import (
    ML_DATA,
    TRAINING_REPORTS,
    MODEL_VERSION,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.cross_validation import (
    run_grouped_cv,
)

from src.ml.training.hyperparameter_tuning import (
    tune_xgboost,
)


def load_train_observed():

    path = (
        ML_DATA
        / "train_observed.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            "TRAIN dataset is empty."
        )

    return df


def save_cv_result(
    result,
    target,
    model_type,
):

    output_dir = (
        TRAINING_REPORTS
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result["fold_metrics"].to_csv(
        output_dir
        / f"{model_type}_fold_metrics.csv",
        index=False,
    )

    with open(
        output_dir
        / f"{model_type}_overall_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result["overall_metrics"],
            file,
            indent=2,
        )


def run_target(
    df,
    target,
):

    print()
    print("=" * 80)
    print(target)
    print("=" * 80)

    positive_rows = int(
        df[target].sum()
    )

    positive_patients = int(
        df.groupby(
            "USUBJID"
        )[target]
        .max()
        .sum()
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        "Patients: "
        f"{df['USUBJID'].nunique():,}"
    )

    print(
        f"Positive rows: "
        f"{positive_rows:,}"
    )

    print(
        f"Positive patients: "
        f"{positive_patients:,}"
    )

    # --------------------------------------------------------
    # Logistic baseline
    # --------------------------------------------------------

    logistic = run_grouped_cv(
        df=df,
        target=target,
        model_type="logistic",
    )

    save_cv_result(
        logistic,
        target,
        "logistic",
    )

    print(
        "Logistic OOF PR-AUC: "
        f"{logistic['overall_metrics']['pr_auc']:.4f}"
    )

    # --------------------------------------------------------
    # XGBoost baseline
    # --------------------------------------------------------

    xgb_baseline = (
        run_grouped_cv(
            df=df,
            target=target,
            model_type="xgboost",
        )
    )

    save_cv_result(
        xgb_baseline,
        target,
        "xgboost_baseline",
    )

    print(
        "XGBoost baseline OOF PR-AUC: "
        f"{xgb_baseline['overall_metrics']['pr_auc']:.4f}"
    )

    # --------------------------------------------------------
    # TRAIN-only tuning
    # --------------------------------------------------------

    tuned = tune_xgboost(
        df=df,
        target=target,
    )

    print(
        "Tuned XGBoost OOF PR-AUC: "
        f"{tuned['cv']['overall_metrics']['pr_auc']:.4f}"
    )

    return {
        "logistic": logistic,
        "xgboost_baseline": (
            xgb_baseline
        ),
        "xgboost_tuned": tuned,
    }


def main():

    print("=" * 80)
    print(
        f"MODEL DEVELOPMENT | {MODEL_VERSION}"
    )
    print("=" * 80)

    train_df = (
        load_train_observed()
    )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        run_target(
            train_df,
            target,
        )


if __name__ == "__main__":
    main()



