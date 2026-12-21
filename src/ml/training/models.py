"""Model factories for development experiments."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


RANDOM_STATE = 42


def build_logistic():
    return LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )


def build_xgboost(
    scale_pos_weight: float,
    **params,
):
    defaults = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 3,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    }

    defaults.update(params)

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        **defaults,
    )


def compute_scale_pos_weight(y) -> float:

    positives = int(y.sum())
    negatives = int(len(y) - positives)

    if positives == 0:
        raise ValueError(
            "Training fold contains no positive observations."
        )

    return negatives / positives

