from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.config import (
    ML_DATA,
    PREPROCESSING_REPORTS,
)


# ============================================================
# TARGETS
# ============================================================

TARGET_COLUMNS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


# ============================================================
# TRACEABILITY COLUMNS
#
# Kept in final CSVs, but NOT supplied to the model.
# ============================================================

TRACEABILITY_COLUMNS = [
    "USUBJID",
    "VISIT",
    "VISIT_DATE",
]


# ============================================================
# COLUMNS THAT MUST NOT ENTER MODEL X
#
# These remain available in the final CSV when useful for
# provenance, but are removed when constructing predictors.
# ============================================================

MODEL_EXCLUSION_COLUMNS = [

    "HAS_NEXT_CYCLE"

    # --------------------------------------------------------
    # Administrative
    # --------------------------------------------------------

    "DSDECOD",
    "DSTERM",

    # --------------------------------------------------------
    # Current-cycle aggregate safety outcomes
    # --------------------------------------------------------

    "MAX_CTCAE",
    "N_AE",

    # --------------------------------------------------------
    # Current-cycle toxicity outcomes
    # --------------------------------------------------------

    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",

    # --------------------------------------------------------
    # Unsupported V1 endpoints
    # --------------------------------------------------------

    "CARDIAC_G3",
    "OTHER_G3",

    # --------------------------------------------------------
    # Imaging / progression variables
    # --------------------------------------------------------

    "PD_FLAG",
    "ORR_FLAG",
    "RECIST_RESPONSE",
    "RECIST_RESPONSE_STD",
    "PCT_CHANGE_FROM_BASELINE",

    # --------------------------------------------------------
    # Redundant dose representation
    # --------------------------------------------------------

    "FULL_DOSE",

    # --------------------------------------------------------
    # Constant missingness indicators
    # --------------------------------------------------------

    "ALP_WAS_MISSING",
    "BILI_WAS_MISSING",
]


# ============================================================
# EVERYTHING THAT MUST LEAVE X
# ============================================================

DROP_FROM_X = (
    TRACEABILITY_COLUMNS
    + MODEL_EXCLUSION_COLUMNS
)


# ============================================================
# TIME-SINCE TOXICITY
# ============================================================

TIME_SINCE_COLUMNS = {
    "TIME_SINCE_ANY_G3": "EVER_HAD_ANY_G3",
    "TIME_SINCE_ANC_G3": "EVER_HAD_ANC_G3",
    "TIME_SINCE_PLT_G3": "EVER_HAD_PLT_G3",
    "TIME_SINCE_LIVER_G3": "EVER_HAD_LIVER_G3",
}

TIME_SINCE_NEVER_VALUE = 9999


# ============================================================
# LOAD FINAL DATASETS
# ============================================================

def load_final_datasets():

    train_df = pd.read_csv(
        ML_DATA / "train_final.csv"
    )

    calibration_df = pd.read_csv(
        ML_DATA / "calibration_final.csv"
    )

    test_df = pd.read_csv(
        ML_DATA / "test_final.csv"
    )

    return (
        train_df,
        calibration_df,
        test_df,
    )


# ============================================================
# VALIDATE INPUT DATASET
# ============================================================

def validate_input_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    required = [
        "USUBJID",
        "CYCLE",
        *TARGET_COLUMNS,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{dataset_name}: missing required "
            f"columns: {missing}"
        )

    if df["USUBJID"].isna().any():

        raise ValueError(
            f"{dataset_name}: missing USUBJID values."
        )

    if df["CYCLE"].isna().any():

        raise ValueError(
            f"{dataset_name}: missing CYCLE values."
        )

    if (df["CYCLE"] < 0).any():

        raise ValueError(
            f"{dataset_name}: negative CYCLE values."
        )

    # --------------------------------------------------------
    # Patient-cycle uniqueness
    # --------------------------------------------------------

    duplicate_rows = df.duplicated(
        ["USUBJID", "CYCLE"]
    ).sum()

    if duplicate_rows:

        raise ValueError(
            f"{dataset_name}: "
            f"{duplicate_rows} duplicate patient-cycle rows."
        )

    # --------------------------------------------------------
    # Binary targets
    # --------------------------------------------------------

    for target in TARGET_COLUMNS:

        values = set(
            df[target]
            .dropna()
            .unique()
        )

        if not values.issubset({0, 1}):

            raise ValueError(
                f"{dataset_name}: "
                f"{target} is not binary: {values}"
            )


# ============================================================
# SPLIT FEATURES AND TARGET
# ============================================================

def split_features_target(
    df: pd.DataFrame,
    target: str,
):
    """
    Create X and y for one target.

    ALL NEXT_* target columns are removed from X.
    This prevents one target from accidentally becoming a
    predictor of another target.
    """

    if target not in TARGET_COLUMNS:

        raise ValueError(
            f"Unknown target: {target}"
        )

    X = df.drop(
        columns=TARGET_COLUMNS,
        errors="ignore",
    ).copy()

    y = df[target].copy()

    return X, y


# ============================================================
# STRUCTURAL BASELINE FEATURES
# ============================================================

def prepare_structural_baseline_features(
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Handle the fact that CYCLE 0 is baseline.

    At baseline there is no previous cycle.

    Therefore:

        *_PREV        -> current value
        *_CHANGE      -> 0
        *_PCT_CHANGE  -> 0

    HAS_PREVIOUS_CYCLE tells the model that this is baseline,
    rather than an observed zero change.
    """

    X = X.copy()

    if "CYCLE" not in X.columns:

        return X

    baseline = X["CYCLE"] == 0

    # --------------------------------------------------------
    # Previous-cycle indicator
    # --------------------------------------------------------

    X["HAS_PREVIOUS_CYCLE"] = (
        X["CYCLE"] > 0
    ).astype(int)

    # --------------------------------------------------------
    # Change / percentage-change features
    # --------------------------------------------------------

    change_columns = [
        col
        for col in X.columns
        if (
            col.endswith("_CHANGE")
            or col.endswith("_PCT_CHANGE")
        )
    ]

    for col in change_columns:

        X.loc[
            baseline & X[col].isna(),
            col,
        ] = 0.0

    # --------------------------------------------------------
    # Previous-cycle features
    # --------------------------------------------------------

    previous_columns = [
        col
        for col in X.columns
        if col.endswith("_PREV")
    ]

    for col in previous_columns:

        current_name = col[:-5]

        if current_name in X.columns:

            X.loc[
                baseline & X[col].isna(),
                col,
            ] = X.loc[
                baseline & X[col].isna(),
                current_name,
            ]

    return X


# ============================================================
# TIME-SINCE TOXICITY
# ============================================================

def prepare_time_since_features(
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Missing TIME_SINCE_* means the toxicity has never occurred
    before the current prediction point.

    Represent:

        EVER_HAD_* = 0
        TIME_SINCE_* = 9999

    for never-observed events.
    """

    X = X.copy()

    for time_col, ever_flag in TIME_SINCE_COLUMNS.items():

        if time_col not in X.columns:

            continue

        X[ever_flag] = (
            X[time_col]
            .notna()
            .astype(int)
        )

        X[time_col] = (
            X[time_col]
            .fillna(TIME_SINCE_NEVER_VALUE)
        )

    return X


# ============================================================
# DROP MODEL-EXCLUDED VARIABLES
# ============================================================

def drop_model_exclusions(
    X: pd.DataFrame,
) -> pd.DataFrame:

    X = X.copy()

    existing = [
        col
        for col in DROP_FROM_X
        if col in X.columns
    ]

    if existing:

        X = X.drop(
            columns=existing,
        )

    return X


# ============================================================
# DETERMINISTIC CLINICAL PREPARATION
# ============================================================

def prepare_clinical_features(
    X: pd.DataFrame,
    dataset_name: str = "DATASET",
) -> pd.DataFrame:
    """
    Apply transformations that do NOT learn statistics.

    Important:
        No medians.
        No scaling.
        No category fitting.

    Those occur later on TRAIN only.
    """

    X = X.copy()

    # --------------------------------------------------------
    # Remove identifiers / administrative / excluded variables
    # --------------------------------------------------------

    X = drop_model_exclusions(X)

    # --------------------------------------------------------
    # Handle baseline structure
    # --------------------------------------------------------

    X = prepare_structural_baseline_features(X)

    # --------------------------------------------------------
    # Encode "never had toxicity" correctly
    # --------------------------------------------------------

    X = prepare_time_since_features(X)

    # --------------------------------------------------------
    # Validate basic structure
    # --------------------------------------------------------

    if X["CYCLE"].isna().any():

        raise ValueError(
            f"{dataset_name}: CYCLE contains NaNs."
        )

    if (X["CYCLE"] < 0).any():

        raise ValueError(
            f"{dataset_name}: negative CYCLE detected."
        )

    return X


# ============================================================
# FEATURE TYPES
# ============================================================

def get_numeric_features(
    X: pd.DataFrame,
):

    return list(
        X.select_dtypes(
            include=["number"],
        ).columns
    )


def get_categorical_features(
    X: pd.DataFrame,
):

    return list(
        X.select_dtypes(
            exclude=["number"],
        ).columns
    )


# ============================================================
# BUILD PREPROCESSOR
# ============================================================

def build_preprocessor(
    numeric_features,
    categorical_features,
    model_type: str,
):
    """
    Build model-specific preprocessing.

    XGBoost:
        numeric median imputation
        categorical imputation + one-hot encoding
        NO scaling

    Logistic:
        numeric median imputation + StandardScaler
        categorical imputation + one-hot encoding
    """

    model_type = model_type.lower()

    if model_type not in {
        "xgboost",
        "logistic",
    }:

        raise ValueError(
            "model_type must be "
            "'xgboost' or 'logistic'."
        )

    # --------------------------------------------------------
    # Numeric pipeline
    # --------------------------------------------------------

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
            ),
        ),
    ]

    # Scaling is needed for Logistic Regression,
    # NOT for XGBoost.
    if model_type == "logistic":

        numeric_steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    # --------------------------------------------------------
    # Categorical pipeline
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    transformers = []

    if numeric_features:

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# FIT ON TRAIN ONLY
# ============================================================

def fit_transform_train(
    X_train: pd.DataFrame,
    model_type: str,
):
    """
    Fit the model-specific preprocessing on TRAIN only.
    """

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

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_type=model_type,
    )

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )

    return (
        preprocessor,
        X_train_processed,
        numeric_features,
        categorical_features,
    )


# ============================================================
# TRANSFORM CALIBRATION / TEST
# ============================================================

def transform_holdout(
    preprocessor,
    X: pd.DataFrame,
):
    """
    Transform calibration/test using the already-fitted
    TRAIN preprocessor.

    No fitting occurs here.
    """

    return preprocessor.transform(
        X
    )


# ============================================================
# FEATURE NAMES AFTER PREPROCESSING
# ============================================================

def get_processed_feature_names(
    preprocessor,
):

    return list(
        preprocessor
        .get_feature_names_out()
    )


# ============================================================
# SAVE PREPROCESSOR
# ============================================================

def save_preprocessor(
    preprocessor,
    path,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        preprocessor,
        path,
    )

    print(
        f"Saved preprocessor -> {path}"
    )


# ============================================================
# LOAD PREPROCESSOR
# ============================================================

def load_preprocessor(
    path,
):

    return joblib.load(
        path
    )


# ============================================================
# PREPROCESS ONE MODEL/TARGET
# ============================================================

def prepare_target_data(
    target: str,
    model_type: str,
):
    """
    Prepare X/y for one target and one model type.

    Example:

        target = NEXT_ANC_G3
        model_type = XGBoost

    The exact same train/calibration/test patients are used.
    """

    print()
    print("=" * 80)
    print(
        f"PREPROCESSING: "
        f"{model_type.upper()} | {target}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Load FINAL datasets
    # --------------------------------------------------------

    (
        train_df,
        calibration_df,
        test_df,
    ) = load_final_datasets()

    # --------------------------------------------------------
    # Validate final datasets
    # --------------------------------------------------------

    validate_input_dataset(
        train_df,
        "TRAIN",
    )

    validate_input_dataset(
        calibration_df,
        "CALIBRATION",
    )

    validate_input_dataset(
        test_df,
        "TEST",
    )

    # --------------------------------------------------------
    # Split X / y
    # --------------------------------------------------------

    X_train, y_train = (
        split_features_target(
            train_df,
            target,
        )
    )

    X_calibration, y_calibration = (
        split_features_target(
            calibration_df,
            target,
        )
    )

    X_test, y_test = (
        split_features_target(
            test_df,
            target,
        )
    )

    # --------------------------------------------------------
    # Deterministic clinical preparation
    # --------------------------------------------------------

    X_train = prepare_clinical_features(
        X_train,
        "TRAIN",
    )

    X_calibration = prepare_clinical_features(
        X_calibration,
        "CALIBRATION",
    )

    X_test = prepare_clinical_features(
        X_test,
        "TEST",
    )

    # --------------------------------------------------------
    # Verify identical predictor schemas
    # --------------------------------------------------------

    if list(X_train.columns) != list(
        X_calibration.columns
    ):

        raise ValueError(
            "TRAIN and CALIBRATION predictor schemas differ."
        )

    if list(X_train.columns) != list(
        X_test.columns
    ):

        raise ValueError(
            "TRAIN and TEST predictor schemas differ."
        )

    # --------------------------------------------------------
    # Fit preprocessing ONLY on TRAIN
    # --------------------------------------------------------

    (
        preprocessor,
        X_train_processed,
        numeric_features,
        categorical_features,
    ) = fit_transform_train(
        X_train,
        model_type=model_type,
    )

    # --------------------------------------------------------
    # Transform calibration/test
    # --------------------------------------------------------

    X_calibration_processed = (
        transform_holdout(
            preprocessor,
            X_calibration,
        )
    )

    X_test_processed = (
        transform_holdout(
            preprocessor,
            X_test,
        )
    )

    # --------------------------------------------------------
    # Feature names
    # --------------------------------------------------------

    processed_feature_names = (
        get_processed_feature_names(
            preprocessor
        )
    )

    # --------------------------------------------------------
    # Save model-specific preprocessor
    # --------------------------------------------------------

    preprocessing_dir = (
        ML_DATA
        / "preprocessing"
        / model_type.lower()
       
    )

    preprocessing_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_preprocessor(
        preprocessor,
        preprocessing_dir
        / "preprocessor.joblib",
    )

    pd.DataFrame(
        {
            "feature": processed_feature_names
        }
    ).to_csv(
        preprocessing_dir
        / "processed_feature_names.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        f"Numeric source features: "
        f"{len(numeric_features)}"
    )

    print(
        f"Categorical source features: "
        f"{len(categorical_features)}"
    )

    print(
        f"Processed features: "
        f"{len(processed_feature_names)}"
    )

    print(
        f"X_train: {X_train_processed.shape}"
    )

    print(
        f"X_cal:   {X_calibration_processed.shape}"
    )

    print(
        f"X_test:  {X_test_processed.shape}"
    )

    print(
        f"Positive rate: "
        f"{y_train.mean():.4%}"
    )

    return {
        "X_train": X_train_processed,
        "y_train": y_train.to_numpy(),

        "X_calibration": (
            X_calibration_processed
        ),
        "y_calibration": (
            y_calibration.to_numpy()
        ),

        "X_test": X_test_processed,
        "y_test": y_test.to_numpy(),

        "preprocessor": preprocessor,

        "source_feature_names": (
            list(X_train.columns)
        ),

        "processed_feature_names": (
            processed_feature_names
        ),

        "numeric_features": (
            numeric_features
        ),

        "categorical_features": (
            categorical_features
        ),
    }


# ============================================================
# OPTIONAL PREPROCESSING REPORT
# ============================================================

def generate_preprocessing_report(
    X: pd.DataFrame,
    report_dir=None,
):

    if report_dir is None:

        report_dir = (
            PREPROCESSING_REPORTS
        )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    numeric = (
        get_numeric_features(X)
    )

    categorical = (
        get_categorical_features(X)
    )

    missing = (
        X.isna()
        .sum()
        .sort_values(
            ascending=False
        )
    )

    missing = missing[
        missing > 0
    ]

    summary = [
        "=" * 60,
        "PREPROCESSING SUMMARY",
        "=" * 60,
        "",
        f"Rows: {len(X):,}",
        f"Features: {X.shape[1]:,}",
        "",
        f"Numeric Features: {len(numeric):,}",
        f"Categorical Features: {len(categorical):,}",
        "",
        f"Remaining Missing Values: "
        f"{int(X.isna().sum().sum()):,}",
    ]

    with open(
        report_dir
        / "preprocessing_summary.txt",
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "\n".join(summary)
        )

    pd.DataFrame(
        {"Feature": X.columns}
    ).to_csv(
        report_dir
        / "feature_names.csv",
        index=False,
    )

    pd.DataFrame(
        {"Feature": numeric}
    ).to_csv(
        report_dir
        / "numeric_features.csv",
        index=False,
    )

    pd.DataFrame(
        {"Feature": categorical}
    ).to_csv(
        report_dir
        / "categorical_features.csv",
        index=False,
    )

    missing.to_csv(
        report_dir
        / "remaining_missing_values.csv"
    )

    print(
        "Preprocessing report generated."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 80)
    print("PREPROCESSING MODULE")
    print("=" * 80)

    for target in TARGET_COLUMNS:

        # XGBoost preprocessing
        prepare_target_data(
            target=target,
            model_type="xgboost",
        )

        # Logistic preprocessing
        prepare_target_data(
            target=target,
            model_type="logistic",
        )

