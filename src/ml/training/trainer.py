import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.utils.config import (
    REPORTS_DIR,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
    get_numeric_features,
    get_categorical_features,
    build_preprocessor,
)

from src.ml.training.logistic import (
    build_logistic_model,
)

from src.ml.training.xgboost_model import (
    build_xgboost_model,
    compute_scale_pos_weight,
)

from src.ml.training.hyperparameter_tuning import (
    tune_xgboost,
)


DEVELOPMENT_REPORTS = (
    REPORTS_DIR
    / "development"
)

DEVELOPMENT_REPORTS.mkdir(
    parents=True,
    exist_ok=True,
)


TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


def choose_cv_folds(
    target: str,
) -> int:

    if target == "NEXT_ANC_G3":
        return 3

    return 5


def make_development_data(
    df: pd.DataFrame,
    target: str,
    model_type: str,
):
    """
    Prepare raw clinical predictors.

    No fitting occurs here.
    """

    X, y = split_features_target(
        df,
        target,
    )

    X = prepare_clinical_features(
        X,
        dataset_name="TRAIN",
    )

    groups = (
        df["USUBJID"]
        .reset_index(drop=True)
    )

    y = y.reset_index(drop=True)

    return (
        X,
        y,
        groups,
    )


def calculate_cv_metrics(
    y_true,
    y_prob,
    threshold=0.50,
):
    """
    Calculate development metrics from out-of-fold
    validation predictions.
    """

    y_pred = (
        np.asarray(y_prob)
        >= threshold
    ).astype(int)

    return {
        "ROC_AUC": roc_auc_score(
            y_true,
            y_prob,
        ),
        "PR_AUC": average_precision_score(
            y_true,
            y_prob,
        ),
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "Balanced_Accuracy": (
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
    }


def grouped_oof_evaluation(
    X,
    y,
    groups,
    model,
    preprocessor,
    target,
    model_name,
):
    """
    Patient-level out-of-fold evaluation.

    Every patient is in validation exactly once.
    Preprocessing is fitted separately inside each fold.
    """

    n_splits = choose_cv_folds(
        target
    )

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    oof_prob = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    fold_rows = []

    for fold, (
        train_idx,
        valid_idx,
    ) in enumerate(
        cv.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        X_fold_train = X.iloc[
            train_idx
        ]

        X_fold_valid = X.iloc[
            valid_idx
        ]

        y_fold_train = y.iloc[
            train_idx
        ]

        y_fold_valid = y.iloc[
            valid_idx
        ]

        # ----------------------------------------------------
        # Fresh preprocessor per fold
        # ----------------------------------------------------

        fold_preprocessor = clone(
            preprocessor
        )

        X_fold_train_processed = (
            fold_preprocessor.fit_transform(
                X_fold_train
            )
        )

        X_fold_valid_processed = (
            fold_preprocessor.transform(
                X_fold_valid
            )
        )

        # ----------------------------------------------------
        # Fresh model per fold
        # ----------------------------------------------------

        fold_model = clone(
            model
        )

        # For XGBoost, the baseline object already has its
        # class-weight parameter.
        fold_model.fit(
            X_fold_train_processed,
            y_fold_train,
        )

        prob = (
            fold_model
            .predict_proba(
                X_fold_valid_processed
            )[:, 1]
        )

        oof_prob[
            valid_idx
        ] = prob

        fold_metrics = calculate_cv_metrics(
            y_fold_valid,
            prob,
        )

        fold_metrics.update({
            "Fold": fold,
            "Model": model_name,
            "Target": target,
            "Validation_Rows": len(
                valid_idx
            ),
            "Validation_Patients": (
                groups.iloc[
                    valid_idx
                ].nunique()
            ),
            "Positive_Events": int(
                y_fold_valid.sum()
            ),
        })

        fold_rows.append(
            fold_metrics
        )

        print(
            f"{model_name} | "
            f"{target} | "
            f"Fold {fold} | "
            f"PR-AUC="
            f"{fold_metrics['PR_AUC']:.4f}"
        )

    if np.isnan(oof_prob).any():

        raise ValueError(
            "Some rows never received an OOF prediction."
        )

    overall_metrics = (
        calculate_cv_metrics(
            y,
            oof_prob,
        )
    )

    fold_metrics_df = pd.DataFrame(
        fold_rows
    )

    return (
        oof_prob,
        overall_metrics,
        fold_metrics_df,
    )


def save_cv_results(
    target: str,
    model_name: str,
    oof_prob,
    overall_metrics,
    fold_metrics,
):

    target_dir = (
        DEVELOPMENT_REPORTS
        / target
        / model_name
    )

    target_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_metrics.to_csv(
        target_dir
        / "fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        [overall_metrics]
    ).to_csv(
        target_dir
        / "oof_metrics.csv",
        index=False,
    )

    np.save(
        target_dir
        / "oof_probabilities.npy",
        oof_prob,
    )


def run_training_development(
    train_model: pd.DataFrame,
    target: str,
):
    """
    Development stage:

        1. prepare data
        2. baseline Logistic CV
        3. baseline XGBoost CV
        4. XGBoost randomized hyperparameter tuning

    Calibration and TEST are deliberately excluded.
    """

    print()
    print("=" * 80)
    print(
        f"DEVELOPMENT: {target}"
    )
    print("=" * 80)

    # ========================================================
    # LOGISTIC BASELINE
    # ========================================================

    (
        X_logistic,
        y,
        groups,
    ) = make_development_data(
        train_model,
        target,
        "logistic",
    )

    numeric_features = (
        get_numeric_features(
            X_logistic
        )
    )

    categorical_features = (
        get_categorical_features(
            X_logistic
        )
    )

    logistic_preprocessor = (
        build_preprocessor(
            numeric_features,
            categorical_features,
            model_type="logistic",
        )
    )

    logistic_model = (
        build_logistic_model()
    )

    print()
    print(
        f"LOGISTIC BASELINE | {target}"
    )

    (
        logistic_oof,
        logistic_metrics,
        logistic_fold_metrics,
    ) = grouped_oof_evaluation(
        X=X_logistic,
        y=y,
        groups=groups,
        model=logistic_model,
        preprocessor=logistic_preprocessor,
        target=target,
        model_name="Logistic",
    )

    save_cv_results(
        target,
        "Logistic",
        logistic_oof,
        logistic_metrics,
        logistic_fold_metrics,
    )

    print(
        "Logistic OOF PR-AUC:",
        round(
            logistic_metrics["PR_AUC"],
            4,
        ),
    )

    # ========================================================
    # XGBOOST BASELINE
    # ========================================================

    (
        X_xgb,
        y_xgb,
        groups_xgb,
    ) = make_development_data(
        train_model,
        target,
        "xgboost",
    )

    numeric_features = (
        get_numeric_features(
            X_xgb
        )
    )

    categorical_features = (
        get_categorical_features(
            X_xgb
        )
    )

    xgb_preprocessor = (
        build_preprocessor(
            numeric_features,
            categorical_features,
            model_type="xgboost",
        )
    )

    scale_pos_weight = (
        compute_scale_pos_weight(
            y_xgb
        )
    )

    xgb_model = build_xgboost_model(
        scale_pos_weight=scale_pos_weight
    )

    print()
    print(
        f"XGBOOST BASELINE | {target}"
    )

    (
        xgb_oof,
        xgb_metrics,
        xgb_fold_metrics,
    ) = grouped_oof_evaluation(
        X=X_xgb,
        y=y_xgb,
        groups=groups_xgb,
        model=xgb_model,
        preprocessor=xgb_preprocessor,
        target=target,
        model_name="XGBoost",
    )

    save_cv_results(
        target,
        "XGBoost",
        xgb_oof,
        xgb_metrics,
        xgb_fold_metrics,
    )

    print(
        "XGBoost OOF PR-AUC:",
        round(
            xgb_metrics["PR_AUC"],
            4,
        ),
    )

    # ========================================================
    # SAVE BASELINE COMPARISON
    # ========================================================

    comparison = pd.DataFrame([
        {
            "Model": "Logistic",
            **logistic_metrics,
        },
        {
            "Model": "XGBoost",
            **xgb_metrics,
        },
    ])

    comparison.to_csv(
        DEVELOPMENT_REPORTS
        / target
        / "baseline_comparison.csv",
        index=False,
    )

    # ========================================================
    # XGBOOST HYPERPARAMETER TUNING
    # ========================================================

    print()
    print(
        f"XGBOOST TUNING | {target}"
    )

    (
        best_pipeline,
        best_params,
        best_cv_pr_auc,
    ) = tune_xgboost(
        X=X_xgb,
        y=y_xgb,
        groups=groups_xgb,
        target=target,
        n_iter=30,
    )

    print()
    print(
        f"Best tuned CV PR-AUC: "
        f"{best_cv_pr_auc:.4f}"
    )

    return {
        "target": target,

        "logistic_oof": logistic_oof,
        "logistic_metrics": logistic_metrics,

        "xgb_oof": xgb_oof,
        "xgb_metrics": xgb_metrics,

        "best_xgb_pipeline": best_pipeline,
        "best_xgb_params": best_params,

        "best_xgb_cv_pr_auc": (
            best_cv_pr_auc
        ),
    }

