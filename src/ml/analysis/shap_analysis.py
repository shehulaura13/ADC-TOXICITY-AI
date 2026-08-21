from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src.ml.analysis._common import (
    TARGETS,
    get_analysis_dir,
    prepare_processed_dataset,
    get_probabilities,
)


# ============================================================
# SHAP
# ============================================================

def run_shap_analysis(
    target: str,
    max_rows: int = 2000,
):

    print()
    print("=" * 80)
    print(
        f"SHAP ANALYSIS | {target}"
    )
    print("=" * 80)

    data = prepare_processed_dataset(
        "test_final.csv",
        target,
        "TEST_SHAP",
    )

    model = data["model"]
    feature_names = data["feature_names"]
    X_processed = data["X_processed"]

    # --------------------------------------------------------
    # Convert sparse matrices when necessary
    # --------------------------------------------------------

    if hasattr(
        X_processed,
        "toarray",
    ):

        X_matrix = (
            X_processed.toarray()
        )

    else:

        X_matrix = np.asarray(
            X_processed
        )

    # --------------------------------------------------------
    # Sample test data for visualization if necessary
    # --------------------------------------------------------

    if len(X_matrix) > max_rows:

        rng = np.random.default_rng(
            42
        )

        indices = rng.choice(
            len(X_matrix),
            size=max_rows,
            replace=False,
        )

        X_matrix = X_matrix[
            indices
        ]

    X_plot = pd.DataFrame(
        X_matrix,
        columns=feature_names,
    )

    # --------------------------------------------------------
    # TreeSHAP
    # --------------------------------------------------------

    explainer = (
        shap.TreeExplainer(
            model
        )
    )

    shap_values = (
        explainer(
            X_plot
        )
    )

    output_dir = get_analysis_dir(
        "shap",
        target,
    )

    # --------------------------------------------------------
    # Global importance
    # --------------------------------------------------------

    mean_abs_shap = (
        np.abs(
            shap_values.values
        )
        .mean(axis=0)
    )

    importance = (
        pd.DataFrame({
            "Feature": feature_names,
            "Mean_Absolute_SHAP": (
                mean_abs_shap
            ),
        })
        .sort_values(
            "Mean_Absolute_SHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance.insert(
        0,
        "Rank",
        range(
            1,
            len(importance) + 1,
        ),
    )

    importance.to_csv(
        output_dir
        / "shap_importance.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Beeswarm
    # --------------------------------------------------------

    shap.summary_plot(
        shap_values,
        X_plot,
        show=False,
        max_display=20,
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
    # Bar
    # --------------------------------------------------------

    shap.summary_plot(
        shap_values,
        X_plot,
        plot_type="bar",
        show=False,
        max_display=20,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "shap_bar.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # One waterfall example
    # --------------------------------------------------------

    explanation_index = 0

    shap.plots.waterfall(
        shap_values[
            explanation_index
        ],
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "shap_waterfall_example.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Print important features
    # --------------------------------------------------------

    print(
        importance.head(20)
        .to_string(index=False)
    )

    print(
        f"\nSaved -> {output_dir}"
    )

    return importance


def main():

    for target in TARGETS:

        run_shap_analysis(
            target
        )


if __name__ == "__main__":
    main()

