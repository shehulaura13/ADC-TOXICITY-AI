from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.frozen_preparation import (
    prepare_frozen_holdout,
)


RANDOM_STATE = 42
MAX_SHAP_ROWS = 1000
TOP_K = 20


def clean_feature_name(
    name: str,
) -> str:
    """
    Remove ColumnTransformer prefixes for readability.

    Example:
        numeric__ALT -> ALT
        categorical__SEX_F -> SEX_F
    """

    if "__" in name:
        return name.split("__", 1)[1]

    return name


def to_dense(X):

    if hasattr(X, "toarray"):
        return X.toarray()

    return np.asarray(X)


def calculate_shap_values(
    model,
    X,
):

    """
    Explain the frozen raw XGBoost model.

    SHAP values here explain the model's raw decision score,
    not the post-hoc calibrated probability.
    """

    explainer = shap.TreeExplainer(
        model
    )

    explanation = explainer(
        X
    )

    values = np.asarray(
        explanation.values
    )

    # Defensive handling for binary classifiers that
    # return an extra output dimension.
    if values.ndim == 3:
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    return (
        explainer,
        explanation,
        values,
    )


def run_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"GLOBAL SHAP | {target}"
    )
    print("=" * 80)

    data = prepare_frozen_holdout(
        target=target,
        filename="test_observed.csv",
        dataset_name="SHAP_TEST",
    )

    package = data["package"]

    model = package["model"]

    X_processed = (
        data["X_processed"]
    )

    feature_names = [
        clean_feature_name(name)
        for name in package[
            "processed_features"
        ]
    ]

    n_rows = min(
        len(data["df"]),
        MAX_SHAP_ROWS,
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = rng.choice(
        len(data["df"]),
        size=n_rows,
        replace=False,
    )

    X_sample = (
        X_processed[indices]
    )

    (
        explainer,
        explanation,
        shap_values,
    ) = calculate_shap_values(
        model,
        X_sample,
    )

    mean_abs_shap = (
        np.abs(shap_values)
        .mean(axis=0)
    )

    importance = pd.DataFrame({
        "FEATURE":
            feature_names,

        "MEAN_ABS_SHAP":
            mean_abs_shap,
    })

    importance = (
        importance
        .sort_values(
            "MEAN_ABS_SHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance.insert(
        0,
        "RANK",
        np.arange(
            1,
            len(importance) + 1,
        ),
    )

    output_dir = (
        REPORTS_DIR
        / "analysis"
        / "shap"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    importance.to_csv(
        output_dir
        / "global_shap_importance.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SHAP summary plot
    # --------------------------------------------------------

    dense_sample = (
        to_dense(X_sample)
    )

    shap.summary_plot(
        shap_values,
        dense_sample,
        feature_names=(
            feature_names
        ),
        max_display=TOP_K,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # SHAP bar plot
    # --------------------------------------------------------

    shap.summary_plot(
        shap_values,
        dense_sample,
        feature_names=(
            feature_names
        ),
        plot_type="bar",
        max_display=TOP_K,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "shap_bar.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    metadata = {
        "target": target,
        "rows_explained":
            int(n_rows),

        "explanation_model":
            "raw frozen XGBoost",

        "note": (
            "SHAP describes model attribution. "
            "It does not establish causality."
        ),
    }

    with open(
        output_dir
        / "shap_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        importance.head(
            TOP_K
        ).to_string(
            index=False
        )
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):
        run_target(target)


if __name__ == "__main__":
    main()

