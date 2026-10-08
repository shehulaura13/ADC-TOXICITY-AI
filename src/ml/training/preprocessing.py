"""Model preprocessing governed by the approved feature policy.

No feature selection decisions or clinical feature engineering
are made here.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.config import ML_DATA
from src.utils.constants import PREDICTION_TARGET_COLUMNS

from src.ml.feature_selection.policy import (
    APPROVED_PREDICTORS,
    predictor_columns,
)


# ------------------------------------------------------------
# Dataset loading
# ------------------------------------------------------------

def load_final_datasets():

    names = (
        "train_final.csv",
        "calibration_final.csv",
        "test_final.csv",
    )

    return tuple(
        pd.read_csv(ML_DATA / name)
        for name in names
    )


# ------------------------------------------------------------
# Input validation
# ------------------------------------------------------------

def validate_input_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    required = {
        "USUBJID",
        "CYCLE",
        "TARGET_CYCLE",
        *PREDICTION_TARGET_COLUMNS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{dataset_name}: missing columns: {sorted(missing)}"
        )

    if df["USUBJID"].isna().any():
        raise ValueError(
            f"{dataset_name}: missing patient identifiers"
        )

    if df[["CYCLE", "TARGET_CYCLE"]].isna().any().any():
        raise ValueError(
            f"{dataset_name}: missing cycle identifiers"
        )

    if df.duplicated(["USUBJID", "CYCLE"]).any():
        raise ValueError(
            f"{dataset_name}: duplicate patient-cycle rows"
        )

    if not df["TARGET_CYCLE"].eq(df["CYCLE"] + 1).all():
        raise ValueError(
            f"{dataset_name}: incorrect target-cycle alignment"
        )

    for target in PREDICTION_TARGET_COLUMNS:

        if not df[target].isin([0, 1]).all():
            raise ValueError(
                f"{dataset_name}: invalid target {target}"
            )

    # Reject missing approved predictors and unexpected columns.
    predictor_columns(df)


# ------------------------------------------------------------
# Feature and target separation
# ------------------------------------------------------------

def split_features_target(
    df: pd.DataFrame,
    target: str,
):
    if target not in PREDICTION_TARGET_COLUMNS:
        raise ValueError(f"Unknown target: {target}")

    if target not in df.columns:
        raise ValueError(f"Missing target: {target}")

    # Keep other columns temporarily so the central policy
    # can audit them. The next function selects X.
    X = df.drop(
        columns=PREDICTION_TARGET_COLUMNS,
        errors="ignore",
    ).copy()

    y = df[target].copy()

    return X, y


# ------------------------------------------------------------
# Deterministic preparation
# ------------------------------------------------------------

def prepare_clinical_features(
    X: pd.DataFrame,
    dataset_name: str = "DATASET",
) -> pd.DataFrame:
    """
    Select already-engineered, approved predictors.

    This function does not fit anything and does not
    create clinical features.
    """

    columns = predictor_columns(X)

    result = X.loc[:, columns].copy()

    if result.columns.tolist() != list(APPROVED_PREDICTORS):
        raise ValueError(
            f"{dataset_name}: approved feature order mismatch"
        )

    if result.columns.duplicated().any():
        raise ValueError(
            f"{dataset_name}: duplicate predictor names"
        )

    return result


# ------------------------------------------------------------
# Feature types
# ------------------------------------------------------------

def get_numeric_features(X: pd.DataFrame) -> list[str]:

    return X.select_dtypes(
        include="number"
    ).columns.tolist()


def get_categorical_features(X: pd.DataFrame) -> list[str]:

    return X.select_dtypes(
        exclude="number"
    ).columns.tolist()


# ------------------------------------------------------------
# Model-specific preprocessing
# ------------------------------------------------------------

def build_preprocessor(
    numeric_features,
    categorical_features,
    model_type: str,
):

    model_type = model_type.lower()

    if model_type not in {"xgboost", "logistic"}:
        raise ValueError(
            "model_type must be xgboost or logistic"
        )

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        )
    ]

    if model_type == "logistic":
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        numeric_steps
    )

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True,
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if not transformers:
        raise ValueError("No model predictors were supplied")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


# ------------------------------------------------------------
# TRAIN-only fitting
# ------------------------------------------------------------

def fit_transform_train(
    X_train: pd.DataFrame,
    model_type: str,
):

    numeric = get_numeric_features(X_train)
    categorical = get_categorical_features(X_train)

    preprocessor = build_preprocessor(
        numeric,
        categorical,
        model_type,
    )

    transformed = preprocessor.fit_transform(X_train)

    return preprocessor, transformed, numeric, categorical


def transform_holdout(
    preprocessor,
    X: pd.DataFrame,
):
    return preprocessor.transform(X)


def get_processed_feature_names(preprocessor):
    return list(preprocessor.get_feature_names_out())


# ------------------------------------------------------------
# Artifact helpers
# ------------------------------------------------------------

def save_preprocessor(preprocessor, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, path)


def load_preprocessor(path):
    return joblib.load(path)


# ------------------------------------------------------------
# Development helper
# ------------------------------------------------------------

def prepare_target_data(
    target: str,
    model_type: str,
):
    """
    Prepare an entire TRAIN/CAL/TEST experiment.

    For descriptive checks or final training preparation.
    Do not use this function to preprocess data
    before grouped cross-validation.
    """

    datasets = load_final_datasets()

    names = ("TRAIN", "CALIBRATION", "TEST")

    for name, df in zip(names, datasets):
        validate_input_dataset(df, name)

    prepared = []

    for name, df in zip(names, datasets):

        X, y = split_features_target(df, target)

        X = prepare_clinical_features(
            X,
            dataset_name=name,
        )

        prepared.append((X, y))

    (X_train, y_train) = prepared[0]
    (X_cal, y_cal) = prepared[1]
    (X_test, y_test) = prepared[2]

    if (
        X_train.columns.tolist() != X_cal.columns.tolist()
        or X_train.columns.tolist() != X_test.columns.tolist()
    ):
        raise ValueError(
            "Predictor schemas differ across partitions"
        )

    (
        preprocessor,
        X_train_processed,
        numeric,
        categorical,
    ) = fit_transform_train(
        X_train,
        model_type,
    )

    X_cal_processed = transform_holdout(
        preprocessor,
        X_cal,
    )

    X_test_processed = transform_holdout(
        preprocessor,
        X_test,
    )

    return {
        "X_train": X_train_processed,
        "y_train": y_train.to_numpy(),
        "X_calibration": X_cal_processed,
        "y_calibration": y_cal.to_numpy(),
        "X_test": X_test_processed,
        "y_test": y_test.to_numpy(),
        "preprocessor": preprocessor,
        "source_feature_names": list(X_train.columns),
        "processed_feature_names":
            get_processed_feature_names(preprocessor),
        "numeric_features": numeric,
        "categorical_features": categorical,
    }


