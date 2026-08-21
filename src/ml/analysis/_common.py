from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
    MODEL_VERSION,
    CURRENT_MODEL_DIR,
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
)


# ============================================================
# CONFIGURATION
# ============================================================



TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

MODEL_NAME = "xgboost"

MODEL_ROOT = CURRENT_MODEL_DIR


ANALYSIS_ROOT = (
    REPORTS_DIR
    / "analysis"
)


# ============================================================
# MODEL ARTIFACT PATH
# ============================================================

def get_model_dir(
    target: str,
) -> Path:

    return (
        MODEL_ROOT
        / target
        / MODEL_NAME
    )


def load_final_artifacts(
    target: str,
):
    """
    Load the frozen final model and the exact TRAIN-fitted
    preprocessing artifact used to create its feature space.
    """

    model_dir = get_model_dir(
        target
    )

    model_path = (
        model_dir / "model.joblib"
    )

    preprocessor_path = (
        model_dir
        / "preprocessor.joblib"
    )

    feature_names_path = (
        model_dir
        / "processed_feature_names.csv"
    )

    for path in [
        model_path,
        preprocessor_path,
        feature_names_path,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing final artifact:\n{path}"
            )

    model = joblib.load(
        model_path
    )

    preprocessor = joblib.load(
        preprocessor_path
    )

    feature_names = pd.read_csv(
        feature_names_path
    )["feature"].tolist()

    return (
        model,
        preprocessor,
        feature_names,
    )


# ============================================================
# LOAD FINAL MODELING POPULATION
# ============================================================

def load_population(
    filename: str,
) -> pd.DataFrame:

    path = (
        ML_DATA / filename
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    df = pd.read_csv(path)

    return get_modeling_population(
        df
    )


# ============================================================
# PREPARE RAW X/Y
# ============================================================

def prepare_raw_xy(
    df: pd.DataFrame,
    target: str,
    dataset_name: str,
):
    """
    Apply exactly the same deterministic preprocessing used
    during model training.

    No fitting occurs here.
    """

    X, y = (
        split_features_target(
            df,
            target,
        )
    )

    X = prepare_clinical_features(
        X,
        dataset_name=dataset_name,
    )

    return (
        X,
        y.astype(int),
    )


# ============================================================
# PREPARE PROCESSED MATRIX
# ============================================================

def prepare_processed_dataset(
    filename: str,
    target: str,
    dataset_name: str,
):
    """
    Load eligible rows and transform them using the frozen
    TRAIN-fitted preprocessing artifact.
    """

    model, preprocessor, feature_names = (
        load_final_artifacts(
            target
        )
    )

    df = load_population(
        filename
    )

    X, y = prepare_raw_xy(
        df,
        target,
        dataset_name,
    )

    X_processed = (
        preprocessor.transform(
            X
        )
    )

    # --------------------------------------------------------
    # Verify model feature-space alignment
    # --------------------------------------------------------

    n_processed = (
        X_processed.shape[1]
    )

    if n_processed != len(
        feature_names
    ):

        raise ValueError(
            f"{dataset_name}: processed feature count "
            f"{n_processed} does not match saved feature "
            f"manifest {len(feature_names)}."
        )

    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "df": df,
        "X": X,
        "y": y,
        "X_processed": X_processed,
    }


# ============================================================
# PREDICTIONS
# ============================================================

def get_probabilities(
    model,
    X_processed,
) -> np.ndarray:

    return (
        model
        .predict_proba(
            X_processed
        )[:, 1]
    )


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

def get_analysis_dir(
    analysis_name: str,
    target: str,
) -> Path:

    output_dir = (
        ANALYSIS_ROOT
        / analysis_name
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir

