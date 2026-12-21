"""Patient-grouped out-of-fold model evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedGroupKFold,
)

from src.ml.training.fold_pipeline import (
    prepare_fold,
)

from src.ml.training.preprocessing import (
    build_preprocessor,
    get_numeric_features,
    get_categorical_features,
)

from src.ml.training.models import (
    build_logistic,
    build_xgboost,
    compute_scale_pos_weight,
)

from src.ml.training.metrics import (
    probability_metrics,
)


RANDOM_STATE = 42


def choose_n_splits(
    df: pd.DataFrame,
    target: str,
) -> int:

    positive_patients = int(
        df.groupby("USUBJID")[target]
        .max()
        .sum()
    )

    if positive_patients < 4:
        raise ValueError(
            f"{target}: too few positive patients "
            "for grouped CV."
        )

    if positive_patients < 20:
        return 3

    return 5


def run_grouped_cv(
    df: pd.DataFrame,
    target: str,
    model_type: str,
    model_params: dict | None = None,
):
    """
    Generate out-of-fold predictions for one endpoint.

    Every population-learned transformation is fitted
    independently inside each CV training fold.
    """

    model_params = (
        model_params or {}
    )

    n_splits = choose_n_splits(
        df,
        target,
    )

    groups = df["USUBJID"].to_numpy()
    y = df[target].astype(int).to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probability = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    fold_rows = []

    for fold, (
        train_index,
        validation_index,
    ) in enumerate(
        cv.split(
            X=df,
            y=y,
            groups=groups,
        ),
        start=1,
    ):

        fold_train = (
            df.iloc[train_index]
            .copy()
            .reset_index(drop=True)
        )

        fold_validation = (
            df.iloc[validation_index]
            .copy()
            .reset_index(drop=True)
        )

        prepared = prepare_fold(
            fold_train,
            fold_validation,
        )

        X_train = prepared["X_train"]
        X_validation = (
            prepared["X_validation"]
        )

        y_train = (
            fold_train[target]
            .astype(int)
            .to_numpy()
        )

        y_validation = (
            fold_validation[target]
            .astype(int)
            .to_numpy()
        )

        numeric = get_numeric_features(
            X_train
        )

        categorical = (
            get_categorical_features(
                X_train
            )
        )

        preprocessor = build_preprocessor(
            numeric_features=numeric,
            categorical_features=categorical,
            model_type=model_type,
        )

        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_validation_processed = (
            preprocessor.transform(
                X_validation
            )
        )

        if model_type == "logistic":

            model = build_logistic()

        elif model_type == "xgboost":

            model = build_xgboost(
                scale_pos_weight=(
                    compute_scale_pos_weight(
                        y_train
                    )
                ),
                **model_params,
            )

        else:
            raise ValueError(
                f"Unknown model type: {model_type}"
            )

        model.fit(
            X_train_processed,
            y_train,
        )

        probability = (
            model.predict_proba(
                X_validation_processed
            )[:, 1]
        )

        oof_probability[
            validation_index
        ] = probability

        fold_metrics = probability_metrics(
            y_validation,
            probability,
        )

        fold_rows.append({
            "fold": fold,
            "n_train_rows": len(fold_train),
            "n_validation_rows": (
                len(fold_validation)
            ),
            "n_train_patients": (
                fold_train["USUBJID"]
                .nunique()
            ),
            "n_validation_patients": (
                fold_validation[
                    "USUBJID"
                ]
                .nunique()
            ),
            "train_positive_rows": int(
                y_train.sum()
            ),
            "validation_positive_rows": int(
                y_validation.sum()
            ),
            "train_positive_patients": int(
                fold_train.groupby(
                    "USUBJID"
                )[target]
                .max()
                .sum()
            ),
            "validation_positive_patients": int(
                fold_validation.groupby(
                    "USUBJID"
                )[target]
                .max()
                .sum()
            ),
            **fold_metrics,
        })

    if np.isnan(
        oof_probability
    ).any():
        raise RuntimeError(
            "OOF predictions are incomplete."
        )

    overall = probability_metrics(
        y,
        oof_probability,
    )

    return {
        "target": target,
        "model_type": model_type,
        "n_splits": n_splits,
        "oof_probability": oof_probability,
        "overall_metrics": overall,
        "fold_metrics": pd.DataFrame(
            fold_rows
        ),
    }

