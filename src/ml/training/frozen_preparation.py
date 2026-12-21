from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.utils.config import (
    ML_DATA,
    MODEL_DIR,
    MODEL_VERSION,
)

from src.ml.imputation.imputation import (
    impute_split,
)

from src.ml.training.fold_pipeline import (
    engineer_features,
)

from src.ml.training.preprocessing import (
    prepare_clinical_features,
)


def get_model_dir(target: str) -> Path:

    return (
        MODEL_DIR
        / MODEL_VERSION
        / target
        / "xgboost"
    )


def load_observed_dataset(
    filename: str,
) -> pd.DataFrame:

    path = ML_DATA / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"Dataset is empty: {path}"
        )

    return df


def load_fallback_values(
    model_dir: Path,
) -> dict:

    path = (
        model_dir
        / "clinical_imputation.json"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def prepare_observed_dataset(
    df: pd.DataFrame,
    target: str,
    fallback_values: dict,
    dataset_name: str,
):

    imputed = impute_split(
        df,
        fallback_values,
    )

    features = engineer_features(
        imputed
    )

    if target not in features.columns:
        raise ValueError(
            f"{dataset_name}: target missing: {target}"
        )

    y = (
        features[target]
        .astype(int)
        .to_numpy()
    )

    X = prepare_clinical_features(
        features,
        dataset_name=dataset_name,
    )

    return {
        "df": features,
        "X": X,
        "y": y,
    }


def load_base_package(
    target: str,
):

    model_dir = get_model_dir(target)

    required = [
        "model.joblib",
        "preprocessor.joblib",
        "clinical_imputation.json",
        "source_feature_names.csv",
        "processed_feature_names.csv",
        "metadata.json",
    ]

    for filename in required:

        path = model_dir / filename

        if not path.exists():
            raise FileNotFoundError(
                f"{target}: missing artifact {path}"
            )

    model = joblib.load(
        model_dir / "model.joblib"
    )

    preprocessor = joblib.load(
        model_dir / "preprocessor.joblib"
    )

    fallback_values = (
        load_fallback_values(model_dir)
    )

    source_features = pd.read_csv(
        model_dir
        / "source_feature_names.csv"
    )["feature"].tolist()

    processed_features = pd.read_csv(
        model_dir
        / "processed_feature_names.csv"
    )["feature"].tolist()

    with open(
        model_dir / "metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    if metadata.get("version") != MODEL_VERSION:
        raise ValueError(
            f"{target}: artifact version mismatch"
        )

    return {
        "model_dir": model_dir,
        "model": model,
        "preprocessor": preprocessor,
        "fallback_values": fallback_values,
        "source_features": source_features,
        "processed_features": processed_features,
        "metadata": metadata,
    }


def prepare_frozen_holdout(
    target: str,
    filename: str,
    dataset_name: str,
):

    package = load_base_package(
        target
    )

    df = load_observed_dataset(
        filename
    )

    prepared = prepare_observed_dataset(
        df=df,
        target=target,
        fallback_values=(
            package["fallback_values"]
        ),
        dataset_name=dataset_name,
    )

    X = prepared["X"]

    if (
        X.columns.tolist()
        != package["source_features"]
    ):
        raise ValueError(
            f"{dataset_name}: source feature "
            "schema differs from frozen TRAIN"
        )

    X_processed = (
        package["preprocessor"]
        .transform(X)
    )

    if (
        X_processed.shape[1]
        != len(
            package[
                "processed_features"
            ]
        )
    ):
        raise ValueError(
            f"{dataset_name}: processed feature "
            "schema mismatch"
        )

    prepared[
        "X_processed"
    ] = X_processed

    prepared[
        "package"
    ] = package

    return prepared

