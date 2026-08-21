import numpy as np
import pandas as pd

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from src.utils.config import REPORTS_DIR

from src.ml.training.preprocessing import (
    get_numeric_features,
    get_categorical_features,
    build_preprocessor,
)


HT_REPORTS = (
    REPORTS_DIR
    / "hyperparameter_tuning"
)

HT_REPORTS.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SEARCH SPACE
# ============================================================

PARAMETER_DISTRIBUTIONS = {

    "model__n_estimators": [
        100,
        200,
        300,
        500,
    ],

    "model__max_depth": [
        2,
        3,
        4,
        5,
        6,
    ],

    "model__learning_rate": [
        0.01,
        0.03,
        0.05,
        0.1,
        0.2,
    ],

    "model__subsample": [
        0.7,
        0.8,
        0.9,
        1.0,
    ],

    "model__colsample_bytree": [
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ],

    "model__min_child_weight": [
        1,
        3,
        5,
        10,
    ],

    "model__gamma": [
        0,
        0.1,
        0.3,
        0.5,
    ],

    "model__reg_alpha": [
        0,
        0.01,
        0.1,
        1.0,
    ],

    "model__reg_lambda": [
        1,
        2,
        5,
        10,
    ],
}


def calculate_scale_pos_weight(
    y,
) -> float:

    y = np.asarray(y)

    positive = np.sum(y == 1)
    negative = np.sum(y == 0)

    if positive == 0:
        return 1.0

    return negative / positive


def choose_cv_folds(
    target: str,
) -> int:
    """
    ANC has only 13 positive patients in TRAIN.
    Use fewer folds for this rare endpoint.
    """

    if target == "NEXT_ANC_G3":
        return 3

    return 5


def tune_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    target: str,
    n_iter: int = 30,
):
    """
    Hyperparameter tuning on TRAIN only.

    The preprocessing object is inside the Pipeline, so it is
    fitted independently inside each CV training fold.
    """

    print()
    print("=" * 80)
    print(
        f"XGBOOST HYPERPARAMETER TUNING | {target}"
    )
    print("=" * 80)

    if len(X) != len(y):
        raise ValueError(
            "X and y have different row counts."
        )

    if len(X) != len(groups):
        raise ValueError(
            "X and groups have different row counts."
        )

    if y.nunique() < 2:
        raise ValueError(
            f"{target}: only one target class present."
        )

    positive_patients = (
        pd.DataFrame({
            "patient": groups,
            "target": y,
        })
        .groupby("patient")["target"]
        .max()
        .sum()
    )

    print(
        f"Rows: {len(X):,}"
    )

    print(
        f"Patients: {groups.nunique():,}"
    )

    print(
        f"Positive rows: {int(y.sum()):,}"
    )

    print(
        f"Positive patients: {int(positive_patients):,}"
    )

    cv_splits = choose_cv_folds(target)

    cv = StratifiedGroupKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=42,
    )

    scale_pos_weight = (
        calculate_scale_pos_weight(y)
    )

    print(
        f"CV folds: {cv_splits}"
    )

    print(
        f"scale_pos_weight: "
        f"{scale_pos_weight:.3f}"
    )

    # --------------------------------------------------------
    # Source feature types
    # --------------------------------------------------------

    numeric_features = (
        get_numeric_features(X)
    )

    categorical_features = (
        get_categorical_features(X)
    )

    # IMPORTANT:
    # XGBoost does NOT use StandardScaler.
    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_type="xgboost",
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                model,
            ),
        ]
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    search.fit(
        X,
        y,
        groups=groups,
    )

    print()
    print(
        f"Best CV PR-AUC: "
        f"{search.best_score_:.4f}"
    )

    print()
    print("Best parameters:")

    for key, value in (
        search.best_params_.items()
    ):

        print(
            f"  "
            f"{key.replace('model__', '')}: "
            f"{value}"
        )

    # --------------------------------------------------------
    # Save complete CV results
    # --------------------------------------------------------

    target_dir = (
        HT_REPORTS / target
    )

    target_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.DataFrame(
        search.cv_results_
    ).sort_values(
        "rank_test_score"
    )

    results.to_csv(
        target_dir
        / "randomized_search_results.csv",
        index=False,
    )

    best_parameters = pd.DataFrame(
        [{
            key.replace(
                "model__",
                "",
            ): value
            for key, value
            in search.best_params_.items()
        }]
    )

    best_parameters[
        "Best_CV_PR_AUC"
    ] = search.best_score_

    best_parameters.to_csv(
        target_dir
        / "best_parameters.csv",
        index=False,
    )

    return (
        search.best_estimator_,
        search.best_params_,
        search.best_score_,
    )

