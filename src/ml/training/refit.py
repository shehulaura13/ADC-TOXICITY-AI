from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.utils.config import (
    ML_DATA,
    MODEL_DIR,
    MODEL_VERSION,
    TRAINING_REPORTS,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.imputation.imputation import (
    fit_fallback_values,
    impute_split,
)

from src.ml.training.fold_pipeline import (
    engineer_features,
)

from src.ml.training.preprocessing import (
    prepare_clinical_features,
    build_preprocessor,
    get_numeric_features,
    get_categorical_features,
)

from src.ml.training.models import (
    build_xgboost,
    compute_scale_pos_weight,
)


def git_commit() -> str:

    try:
        return (
            subprocess.check_output(
                [
                    "git",
                    "rev-parse",
                    "HEAD",
                ],
                text=True,
            )
            .strip()
        )

    except Exception:
        return "UNKNOWN"


def json_safe(value):

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    return value


def load_best_params(
    target: str,
) -> dict:

    path = (
        TRAINING_REPORTS
        / target
        / "best_params.json"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_development_metrics(
    target: str,
):

    root = (
        TRAINING_REPORTS
        / target
    )

    metrics = {}

    for name in [
        "logistic_overall_metrics",
        "xgboost_baseline_overall_metrics",
        "tuned_xgboost_overall_metrics",
    ]:

        path = root / f"{name}.json"

        if path.exists():

            with open(
                path,
                "r",
                encoding="utf-8",
            ) as file:
                metrics[name] = json.load(
                    file
                )

    return metrics


def refit_target(
    target: str,
    train_df: pd.DataFrame,
):

    print()
    print("=" * 80)
    print(
        f"FINAL REFIT | {target}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Final TRAIN-wide clinical imputation
    # --------------------------------------------------------

    fallback_values = (
        fit_fallback_values(
            train_df
        )
    )

    train_imputed = impute_split(
        train_df,
        fallback_values,
    )

    # --------------------------------------------------------
    # Deterministic feature engineering
    # --------------------------------------------------------

    train_features = engineer_features(
        train_imputed
    )

    y_train = (
        train_features[target]
        .astype(int)
        .to_numpy()
    )

    X_train = (
        prepare_clinical_features(
            train_features,
            dataset_name="FINAL_TRAIN",
        )
    )

    # --------------------------------------------------------
    # Final TRAIN-fitted sklearn preprocessing
    # --------------------------------------------------------

    numeric_features = (
        get_numeric_features(
            X_train
        )
    )

    categorical_features = (
        get_categorical_features(
            X_train
        )
    )

    preprocessor = (
        build_preprocessor(
            numeric_features=(
                numeric_features
            ),
            categorical_features=(
                categorical_features
            ),
            model_type="xgboost",
        )
    )

    X_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )

    # --------------------------------------------------------
    # Final XGBoost
    # --------------------------------------------------------

    best_params = (
        load_best_params(
            target
        )
    )

    scale_pos_weight = (
        compute_scale_pos_weight(
            y_train
        )
    )

    model = build_xgboost(
        scale_pos_weight=(
            scale_pos_weight
        ),
        **best_params,
    )

    model.fit(
        X_processed,
        y_train,
    )

    # --------------------------------------------------------
    # Artifact directory
    # --------------------------------------------------------

    output_dir = (
        MODEL_DIR
        / MODEL_VERSION
        / target
        / "xgboost"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save model / preprocessor
    # --------------------------------------------------------

    joblib.dump(
        model,
        output_dir
        / "model.joblib",
    )

    joblib.dump(
        preprocessor,
        output_dir
        / "preprocessor.joblib",
    )

    # --------------------------------------------------------
    # Final clinical imputation parameters
    # --------------------------------------------------------

    safe_fallbacks = {
        key: json_safe(value)
        for key, value
        in fallback_values.items()
    }

    with open(
        output_dir
        / "clinical_imputation.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            safe_fallbacks,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Feature schemas
    # --------------------------------------------------------

    pd.DataFrame({
        "feature":
            X_train.columns.tolist()
    }).to_csv(
        output_dir
        / "source_feature_names.csv",
        index=False,
    )

    processed_features = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    pd.DataFrame({
        "feature":
            processed_features
    }).to_csv(
        output_dir
        / "processed_feature_names.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    positive_patients = int(
        train_features
        .groupby("USUBJID")[target]
        .max()
        .sum()
    )

    metadata = {
        "version": MODEL_VERSION,
        "status": (
            "refit_on_full_train"
        ),
        "target": target,
        "algorithm": (
            "XGBClassifier"
        ),
        "training_source": (
            "train_observed.csv"
        ),
        "training_rows": (
            int(len(train_features))
        ),
        "training_patients": int(
            train_features[
                "USUBJID"
            ].nunique()
        ),
        "positive_rows": int(
            y_train.sum()
        ),
        "positive_patients": (
            positive_patients
        ),
        "positive_prevalence": float(
            y_train.mean()
        ),
        "scale_pos_weight": float(
            scale_pos_weight
        ),
        "source_feature_count": int(
            X_train.shape[1]
        ),
        "processed_feature_count": int(
            X_processed.shape[1]
        ),
        "best_params": (
            best_params
        ),
        "development_metrics": (
            load_development_metrics(
                target
            )
        ),
        "git_commit": (
            git_commit()
        ),
        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "test_used": False,
    }

    with open(
        output_dir
        / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        f"TRAIN rows: "
        f"{len(train_features):,}"
    )

    print(
        f"TRAIN patients: "
        f"{train_features['USUBJID'].nunique():,}"
    )

    print(
        f"Positive rows: "
        f"{int(y_train.sum()):,}"
    )

    print(
        f"Model saved -> "
        f"{output_dir}"
    )


def main():

    path = (
        ML_DATA
        / "train_observed.csv"
    )

    train_df = pd.read_csv(
        path
    )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        refit_target(
            target,
            train_df,
        )


if __name__ == "__main__":
    main()


