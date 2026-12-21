"""TRAIN-only randomized XGBoost hyperparameter search."""

from __future__ import annotations

import json

import pandas as pd

from sklearn.model_selection import (
    ParameterSampler,
)

from src.utils.config import (
    TRAINING_REPORTS,
)

from src.ml.training.cross_validation import (
    run_grouped_cv,
)


RANDOM_STATE = 42
N_ITER = 25


PARAMETER_SPACE = {
    "n_estimators": [
        200,
        300,
        500,
    ],
    "max_depth": [
        3,
        4,
        6,
    ],
    "learning_rate": [
        0.03,
        0.05,
        0.1,
    ],
    "subsample": [
        0.8,
        0.9,
        1.0,
    ],
    "colsample_bytree": [
        0.7,
        0.9,
        1.0,
    ],
    "min_child_weight": [
        1,
        3,
        5,
    ],
    "gamma": [
        0.0,
        0.3,
        0.5,
    ],
    "reg_alpha": [
        0.0,
        0.01,
        0.1,
    ],
    "reg_lambda": [
        1.0,
        2.0,
        5.0,
    ],
}


def tune_xgboost(
    df: pd.DataFrame,
    target: str,
):

    candidates = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        )
    )

    rows = []

    best_result = None
    best_score = float("-inf")

    for index, params in enumerate(
        candidates,
        start=1,
    ):

        print(
            f"{target}: tuning "
            f"{index}/{len(candidates)}"
        )

        result = run_grouped_cv(
            df=df,
            target=target,
            model_type="xgboost",
            model_params=params,
        )

        score = (
            result[
                "overall_metrics"
            ]["pr_auc"]
        )

        rows.append({
            "candidate": index,
            "pr_auc": score,
            "roc_auc": (
                result[
                    "overall_metrics"
                ]["roc_auc"]
            ),
            **params,
        })

        if score > best_score:
            best_score = score
            best_result = {
                "params": params,
                "cv": result,
            }

    if best_result is None:
        raise RuntimeError(
            "Hyperparameter search failed."
        )

    output_dir = (
        TRAINING_REPORTS
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).sort_values(
        "pr_auc",
        ascending=False,
    ).to_csv(
        output_dir
        / "hyperparameter_search.csv",
        index=False,
    )

    with open(
        output_dir
        / "best_params.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            best_result["params"],
            file,
            indent=2,
        )


    best_result["cv"]["fold_metrics"].to_csv(
    output_dir / "tuned_xgboost_fold_metrics.csv",
    index=False,
)

    with open(
        output_dir / "tuned_xgboost_overall_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            best_result["cv"]["overall_metrics"],
            file,
            indent=2,
        )



       

    return best_result


