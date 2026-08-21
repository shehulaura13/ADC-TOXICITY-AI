from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
    MODEL_VERSION,
    CURRENT_MODEL_DIR
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
    get_numeric_features,
    get_categorical_features,
    build_preprocessor,
)

from src.ml.training.xgboost_model import (
    compute_scale_pos_weight,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

RANDOM_STATE = 42



# -------------------------------------------------------------------------
# Reports
# -------------------------------------------------------------------------

TUNING_REPORTS = (
    REPORTS_DIR
    / "hyperparameter_tuning"
)

FINAL_REPORTS = (
    REPORTS_DIR
    / "final_test"
)

# -------------------------------------------------------------------------
# Final model artifacts
# -------------------------------------------------------------------------

FINAL_MODELS = CURRENT_MODEL_DIR


# -------------------------------------------------------------------------
# Locked-test row-level prediction artifacts
#
# IMPORTANT:
# These are kept separately from reports because they are DATA artifacts
# consumed by downstream SHAP / subgroup / error analysis.
# -------------------------------------------------------------------------

FINAL_TEST_PREDICTIONS = (
    ML_DATA
    / "final_test"
)

# -------------------------------------------------------------------------
# Provisional threshold
#
# This is NOT the final clinical threshold.
# Threshold selection happens later.
# -------------------------------------------------------------------------

PROVISIONAL_THRESHOLD = 0.50


# =============================================================================
# LOAD FINAL DATASET
# =============================================================================

def load_final_dataset(
    filename: str,
) -> pd.DataFrame:
    """
    Load one of the frozen final ML datasets.

    Expected:
        train_final.csv
        test_final.csv
    """

    path = ML_DATA / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"Dataset is empty:\n{path}"
        )

    return df


# =============================================================================
# LOAD BEST HYPERPARAMETERS
# =============================================================================

def load_best_hyperparameters(
    target: str,
) -> dict:
    """
    Load XGBoost hyperparameters selected previously using
    TRAIN-only cross-validation.

    IMPORTANT:
        No tuning occurs during final refit.

    The locked TEST set is never used to select parameters.
    """

    path = (
        TUNING_REPORTS
        / target
        / "best_parameters.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Best-parameter file not found:\n{path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"Best-parameter file is empty:\n{path}"
        )

    row = df.iloc[0].to_dict()

    # ---------------------------------------------------------------------
    # Remove reporting-only field
    # ---------------------------------------------------------------------

    best_cv_pr_auc = row.pop(
        "Best_CV_PR_AUC",
        None,
    )

    # ---------------------------------------------------------------------
    # Expected XGBoost parameter types
    # ---------------------------------------------------------------------

    integer_parameters = {
        "n_estimators",
        "max_depth",
        "min_child_weight",
    }

    float_parameters = {
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "gamma",
        "reg_alpha",
        "reg_lambda",
    }

    params = {}

    for key, value in row.items():

        if pd.isna(value):
            continue

        # Ignore accidental model-prefix fields if they appear.
        clean_key = key.replace(
            "model__",
            "",
        )

        if clean_key in integer_parameters:

            params[clean_key] = int(value)

        elif clean_key in float_parameters:

            params[clean_key] = float(value)

        else:

            params[clean_key] = value

    print(
        f"\nSelected parameters for {target}:"
    )

    for key, value in params.items():

        print(
            f"  {key}: {value}"
        )

    if best_cv_pr_auc is not None:

        print(
            f"Best CV PR-AUC: "
            f"{float(best_cv_pr_auc):.4f}"
        )

    return params


# =============================================================================
# BUILD FINAL XGBOOST MODEL
# =============================================================================

def build_final_xgboost(
    params: dict,
    scale_pos_weight: float,
) -> XGBClassifier:
    """
    Construct the final XGBoost classifier.

    Parameters were selected previously using TRAIN-only CV.

    The final model is then fitted on ALL eligible TRAIN rows.
    """

    return XGBClassifier(
        objective="binary:logistic",

        # Appropriate development metric for imbalanced toxicity endpoints.
        eval_metric="aucpr",

        scale_pos_weight=scale_pos_weight,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        tree_method="hist",

        **params,
    )


# =============================================================================
# FINAL TEST METRICS
# =============================================================================

def calculate_test_metrics(
    y_true,
    probabilities,
    threshold: float = PROVISIONAL_THRESHOLD,
) -> dict:
    """
    Calculate locked-test performance metrics.

    IMPORTANT:
        The threshold supplied here is currently provisional.
        Final clinical threshold selection happens later.
    """

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    metrics = {
        "N": int(len(y_true)),

        "Positive": int(
            y_true.sum()
        ),

        "Prevalence": float(
            y_true.mean()
        ),

        "PR_AUC": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "Recall_Sensitivity": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "Specificity": float(
            specificity
        ),

        "F1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "MCC": float(
            matthews_corrcoef(
                y_true,
                predictions,
            )
        ),

        "Brier": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),

        "Log_Loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Threshold": float(
            threshold
        ),
    }

    return metrics


# =============================================================================
# PREPARE FINAL TRAIN / TEST
# =============================================================================

def prepare_final_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
):
    """
    Prepare the final eligible TRAIN and TEST populations.

    Rules:
        1. Remove terminal cycles.
        2. Separate X and y.
        3. Apply deterministic clinical preparation.
        4. Fit preprocessing ONLY on TRAIN.
        5. Transform TEST using the TRAIN-fitted preprocessor.

    There is no fitting of preprocessing on TEST.
    """

    # -------------------------------------------------------------------------
    # Remove terminal rows
    # -------------------------------------------------------------------------

    train_model = get_modeling_population(
        train_df
    )

    test_model = get_modeling_population(
        test_df
    )

    print(
        f"{target} | eligible TRAIN rows: "
        f"{len(train_model):,}"
    )

    print(
        f"{target} | eligible TEST rows: "
        f"{len(test_model):,}"
    )

    # -------------------------------------------------------------------------
    # X / y
    # -------------------------------------------------------------------------

    X_train, y_train = split_features_target(
        train_model,
        target,
    )

    X_test, y_test = split_features_target(
        test_model,
        target,
    )

    # -------------------------------------------------------------------------
    # Deterministic clinical preparation
    #
    # This should NOT learn parameters from TEST.
    # -------------------------------------------------------------------------

    X_train = prepare_clinical_features(
        X_train,
        dataset_name="FINAL_TRAIN",
    )

    X_test = prepare_clinical_features(
        X_test,
        dataset_name="FINAL_TEST",
    )

    # -------------------------------------------------------------------------
    # Schema verification
    # -------------------------------------------------------------------------

    if list(X_train.columns) != list(
        X_test.columns
    ):

        missing_in_test = sorted(
            set(X_train.columns)
            - set(X_test.columns)
        )

        missing_in_train = sorted(
            set(X_test.columns)
            - set(X_train.columns)
        )

        raise ValueError(
            "TRAIN and TEST predictor schemas differ.\n"
            f"Missing in TEST: {missing_in_test}\n"
            f"Missing in TRAIN: {missing_in_train}"
        )

    # -------------------------------------------------------------------------
    # Determine feature types from TRAIN
    # -------------------------------------------------------------------------

    numeric_features = get_numeric_features(
        X_train
    )

    categorical_features = (
        get_categorical_features(
            X_train
        )
    )

    print(
        f"{target} | numeric source features: "
        f"{len(numeric_features)}"
    )

    print(
        f"{target} | categorical source features: "
        f"{len(categorical_features)}"
    )

    # -------------------------------------------------------------------------
    # Build XGBoost-specific preprocessor
    #
    # No standard scaling is required for XGBoost.
    # -------------------------------------------------------------------------

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_type="xgboost",
    )

    # -------------------------------------------------------------------------
    # FIT ONLY ON TRAIN
    # -------------------------------------------------------------------------

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )

    # -------------------------------------------------------------------------
    # TRANSFORM TEST ONLY
    # -------------------------------------------------------------------------

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )

    return {
        "train_model": train_model,
        "test_model": test_model,

        "X_train": X_train,
        "y_train": y_train,

        "X_test": X_test,
        "y_test": y_test,

        "X_train_processed": (
            X_train_processed
        ),

        "X_test_processed": (
            X_test_processed
        ),

        "preprocessor": preprocessor,

        "numeric_features": (
            numeric_features
        ),

        "categorical_features": (
            categorical_features
        ),
    }


# =============================================================================
# SAVE FINAL ARTIFACTS
# =============================================================================

def save_final_artifacts(
    target: str,
    model,
    preprocessor,
    metrics: dict,
    feature_names,
    source_feature_names,
):
    """
    Save final model artifacts and metadata.

    These artifacts are sufficient to reproduce inference
    for this model version.
    """

    model_dir = (
        FINAL_MODELS
        / target
        / "xgboost"
    )

    report_dir = (
        FINAL_REPORTS
        / target
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------

    joblib.dump(
        model,
        model_dir / "model.joblib",
    )

    # -------------------------------------------------------------------------
    # TRAIN-fitted preprocessor
    # -------------------------------------------------------------------------

    joblib.dump(
        preprocessor,
        model_dir / "preprocessor.joblib",
    )

    # -------------------------------------------------------------------------
    # Processed feature names
    # -------------------------------------------------------------------------

    pd.DataFrame(
        {
            "feature": feature_names,
        }
    ).to_csv(
        model_dir
        / "processed_feature_names.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Original source feature names
    # -------------------------------------------------------------------------

    pd.DataFrame(
        {
            "feature": source_feature_names,
        }
    ).to_csv(
        model_dir
        / "source_feature_names.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Final test metrics
    # -------------------------------------------------------------------------

    pd.DataFrame(
        [metrics]
    ).to_csv(
        report_dir
        / "test_metrics.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    metadata = {
        "model_name": "XGBoost",

        "target": target,

        "version": MODEL_VERSION,

        "training_dataset": (
            "train_final.csv"
        ),

        "test_dataset": (
            "test_final.csv"
        ),

        "training_population": (
            "rows_with_observed_next_cycle"
        ),

        "n_source_features": int(
            len(source_feature_names)
        ),

        "n_processed_features": int(
            len(feature_names)
        ),

        "training_date_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "random_state": RANDOM_STATE,

        "threshold": PROVISIONAL_THRESHOLD,

        "threshold_status": (
            "provisional"
        ),

        "calibration": None,

        "conformal": None,

        "model_artifact": (
            "model.joblib"
        ),

        "preprocessor_artifact": (
            "preprocessor.joblib"
        ),

        "processed_feature_names_artifact": (
            "processed_feature_names.csv"
        ),

        "source_feature_names_artifact": (
            "source_feature_names.csv"
        ),

        "test_prediction_artifact": (
            "data/ml/final_test/"
            f"{target}/test_predictions.csv"
        ),

        "test_metrics": metrics,
    }

    with open(
        model_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )

    return model_dir


# =============================================================================
# SAVE LOCKED TEST PREDICTIONS
# =============================================================================

def save_locked_test_predictions(
    target: str,
    test_model: pd.DataFrame,
    test_probabilities: np.ndarray,
):
    """
    Save the complete eligible TEST rows together with model predictions.

    This artifact is intentionally rich.

    It is the primary input for:
        - SHAP
        - feature importance context
        - subgroup analysis
        - error analysis
        - later threshold analysis

    The TEST set remains locked:
        no fitting
        no hyperparameter tuning
        no threshold optimization
    """

    prediction_dir = (
        FINAL_TEST_PREDICTIONS
        / target
    )

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = (
        test_model
        .copy()
        .reset_index(drop=True)
    )

    test_probabilities = np.asarray(
        test_probabilities,
        dtype=float,
    )

    if len(predictions) != len(
        test_probabilities
    ):
        raise ValueError(
            "Prediction length does not match "
            "TEST population length."
        )

    # -------------------------------------------------------------------------
    # Explicit target copy
    # -------------------------------------------------------------------------

    predictions["TARGET"] = (
        predictions[target]
    )

    # -------------------------------------------------------------------------
    # Model probability
    # -------------------------------------------------------------------------

    predictions[
        "PREDICTED_PROBABILITY"
    ] = test_probabilities

    # -------------------------------------------------------------------------
    # Provisional 0.50 classification
    # -------------------------------------------------------------------------

    predictions[
        "PREDICTED_CLASS_050"
    ] = (
        test_probabilities
        >= PROVISIONAL_THRESHOLD
    ).astype(int)

    # -------------------------------------------------------------------------
    # Error type
    # -------------------------------------------------------------------------

    predictions[
        "ERROR_TYPE_050"
    ] = np.select(
        [
            (
                (predictions[target] == 1)
                & (
                    predictions[
                        "PREDICTED_CLASS_050"
                    ] == 1
                )
            ),

            (
                (predictions[target] == 0)
                & (
                    predictions[
                        "PREDICTED_CLASS_050"
                    ] == 0
                )
            ),

            (
                (predictions[target] == 0)
                & (
                    predictions[
                        "PREDICTED_CLASS_050"
                    ] == 1
                )
            ),

            (
                (predictions[target] == 1)
                & (
                    predictions[
                        "PREDICTED_CLASS_050"
                    ] == 0
                )
            ),
        ],
        [
            "TP",
            "TN",
            "FP",
            "FN",
        ],
        default="UNKNOWN",
    )

    # -------------------------------------------------------------------------
    # Save CSV
    # -------------------------------------------------------------------------

    prediction_path = (
        prediction_dir
        / "test_predictions.csv"
    )

    predictions.to_csv(
        prediction_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Save metadata
    # -------------------------------------------------------------------------

    prediction_metadata = {
        "target": target,

        "dataset": (
            "test_final.csv"
        ),

        "population": (
            "eligible_rows_with_observed_next_cycle"
        ),

        "n_rows": int(
            len(predictions)
        ),

        "positive_rows": int(
            predictions[target].sum()
        ),

        "prevalence": float(
            predictions[target].mean()
        ),

        "threshold": (
            PROVISIONAL_THRESHOLD
        ),

        "threshold_status": (
            "provisional"
        ),

        "model_version": MODEL_VERSION,

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "prediction_artifact": (
            "test_predictions.csv"
        ),
    }

    with open(
        prediction_dir
        / "prediction_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            prediction_metadata,
            f,
            indent=4,
        )

    print(
        f"Saved locked-test predictions -> "
        f"{prediction_path}"
    )

    return predictions


# =============================================================================
# FINAL REFIT FOR ONE TARGET
# =============================================================================

def refit_target(
    target: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    """
    Final refit for one toxicity endpoint.

    Workflow:

        eligible TRAIN
              ↓
        TRAIN-fitted preprocessing
              ↓
        selected hyperparameters
              ↓
        fit on ALL eligible TRAIN
              ↓
        predict LOCKED TEST
              ↓
        evaluate once
              ↓
        save artifacts
    """

    print()
    print("=" * 80)
    print(
        f"FINAL REFIT: {target}"
    )
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Prepare populations
    # -------------------------------------------------------------------------

    data = prepare_final_train_test(
        train_df=train_df,
        test_df=test_df,
        target=target,
    )

    X_train_processed = (
        data["X_train_processed"]
    )

    X_test_processed = (
        data["X_test_processed"]
    )

    y_train = (
        data["y_train"]
        .astype(int)
        .to_numpy()
    )

    y_test = (
        data["y_test"]
        .astype(int)
        .to_numpy()
    )

    # -------------------------------------------------------------------------
    # Class imbalance
    # -------------------------------------------------------------------------

    scale_pos_weight = (
        compute_scale_pos_weight(
            y_train
        )
    )

    print(
        f"TRAIN positives: "
        f"{int(y_train.sum()):,}"
    )

    print(
        f"TRAIN rows: "
        f"{len(y_train):,}"
    )

    print(
        f"scale_pos_weight: "
        f"{scale_pos_weight:.3f}"
    )

    # -------------------------------------------------------------------------
    # Load TRAIN-selected parameters
    # -------------------------------------------------------------------------

    best_params = (
        load_best_hyperparameters(
            target
        )
    )

    # -------------------------------------------------------------------------
    # Build final model
    # -------------------------------------------------------------------------

    model = build_final_xgboost(
        params=best_params,
        scale_pos_weight=scale_pos_weight,
    )

    print(
        "\nFitting final XGBoost on "
        "ALL eligible TRAIN rows..."
    )

    model.fit(
        X_train_processed,
        y_train,
    )

    # -------------------------------------------------------------------------
    # LOCKED TEST
    # -------------------------------------------------------------------------

    print(
        "\nEvaluating on LOCKED TEST..."
    )

    test_probabilities = (
        model.predict_proba(
            X_test_processed
        )[:, 1]
    )

    # -------------------------------------------------------------------------
    # IMPORTANT
    #
    # 0.50 is NOT the final clinical threshold.
    # It is simply a provisional threshold so that we can
    # produce the initial locked-test diagnostic metrics.
    #
    # Later:
    #
    # calibration → threshold selection
    #
    # The locked test must not be used to choose that threshold.
    # -------------------------------------------------------------------------

    metrics = calculate_test_metrics(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=PROVISIONAL_THRESHOLD,
    )

    print()
    print("FINAL TEST METRICS")
    print()

    for key, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{key:25s}: "
                f"{value:.4f}"
            )

        else:

            print(
                f"{key:25s}: "
                f"{value}"
            )

    # -------------------------------------------------------------------------
    # Save complete locked-test prediction artifact
    # -------------------------------------------------------------------------

    predictions = save_locked_test_predictions(
        target=target,
        test_model=data["test_model"],
        test_probabilities=test_probabilities,
    )

    # -------------------------------------------------------------------------
    # Processed feature names
    # -------------------------------------------------------------------------

    feature_names = list(
        data["preprocessor"]
        .get_feature_names_out()
    )

    # -------------------------------------------------------------------------
    # Original source feature names
    # -------------------------------------------------------------------------

    source_feature_names = list(
        data["X_train"].columns
    )

    # -------------------------------------------------------------------------
    # Save model artifacts
    # -------------------------------------------------------------------------

    model_dir = save_final_artifacts(
        target=target,
        model=model,
        preprocessor=data[
            "preprocessor"
        ],
        metrics=metrics,
        feature_names=feature_names,
        source_feature_names=source_feature_names,
    )

    print(
        f"\nFinal artifacts saved -> "
        f"{model_dir}"
    )

    return {
        "target": target,

        "model": model,

        "preprocessor": data[
            "preprocessor"
        ],

        "metrics": metrics,

        "predictions": predictions,

        "feature_names": feature_names,

        "source_feature_names": (
            source_feature_names
        ),
    }


# =============================================================================
# MAIN
# =============================================================================

def run_refit():
    """
    Execute final refit and locked-test evaluation for all toxicity endpoints.
    """

    print("=" * 80)
    print(
        "FINAL REFIT + LOCKED TEST EVALUATION"
    )
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Load frozen datasets
    # -------------------------------------------------------------------------

    train_df = load_final_dataset(
        "train_final.csv"
    )

    test_df = load_final_dataset(
        "test_final.csv"
    )

    print(
        f"TRAIN source rows: "
        f"{len(train_df):,}"
    )

    print(
        f"TEST source rows: "
        f"{len(test_df):,}"
    )

    # -------------------------------------------------------------------------
    # Run each endpoint
    # -------------------------------------------------------------------------

    all_results = []

    for target in TARGETS:

        result = refit_target(
            target=target,
            train_df=train_df,
            test_df=test_df,
        )

        all_results.append(
            result
        )

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------

    summary = pd.DataFrame(
        [
            {
                "Target": result["target"],
                **result["metrics"],
            }
            for result in all_results
        ]
    )

    FINAL_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        FINAL_REPORTS
        / "final_test_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "FINAL TEST SUMMARY"
    )
    print("=" * 80)

    print(
        summary[
            [
                "Target",
                "PR_AUC",
                "ROC_AUC",
                "Precision",
                "Recall_Sensitivity",
                "Specificity",
                "F1",
                "Balanced_Accuracy",
                "MCC",
                "Brier",
                "Log_Loss",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved summary -> "
        f"{summary_path}"
    )

    print()
    print("=" * 80)
    print(
        "FINAL REFIT + TEST EVALUATION COMPLETE"
    )
    print("=" * 80)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    run_refit()

