"""Fold-isolated longitudinal preparation for model development."""

from __future__ import annotations

import pandas as pd

from src.ml.imputation.imputation import (
    fit_fallback_values,
    impute_split,
)

from src.ml.features.temporal import (
    build_temporal_features,
)

from src.ml.features.exposure import (
    build_exposure_features,
)

from src.ml.features.clinical_scores import (
    build_clinical_scores,
)

from src.ml.features.toxicity import (
    build_toxicity_features,
)

from src.ml.training.preprocessing import (
    prepare_clinical_features,
)


def engineer_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Deterministic feature engineering.

    No population statistics are learned here.
    """

    result = (
        df
        .sort_values(["USUBJID", "CYCLE"])
        .reset_index(drop=True)
        .copy()
    )

    result = build_temporal_features(result)
    result = build_exposure_features(result)
    result = build_clinical_scores(result)
    result = build_toxicity_features(result)

    return result


def prepare_fold(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
):
    """
    Fit longitudinal imputation parameters on the
    current CV-training patients only.

    Apply those parameters to both fold partitions.
    """

    fallback_values = fit_fallback_values(
        train_df
    )

    train_imputed = impute_split(
        train_df,
        fallback_values,
    )

    validation_imputed = impute_split(
        validation_df,
        fallback_values,
    )

    train_features = engineer_features(
        train_imputed
    )

    validation_features = engineer_features(
        validation_imputed
    )

    X_train = prepare_clinical_features(
        train_features,
        dataset_name="CV_TRAIN",
    )

    X_validation = prepare_clinical_features(
        validation_features,
        dataset_name="CV_VALIDATION",
    )

    if (
        X_train.columns.tolist()
        != X_validation.columns.tolist()
    ):
        raise ValueError(
            "CV train/validation predictor schemas differ."
        )

    return {
        "train_features": train_features,
        "validation_features": validation_features,
        "X_train": X_train,
        "X_validation": X_validation,
        "fallback_values": fallback_values,
    }

