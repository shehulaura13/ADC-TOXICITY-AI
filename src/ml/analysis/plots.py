
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.ml.analysis._common import TARGETS
from src.utils.config import REPORTS_DIR


# =============================================================================
# CONFIG
# =============================================================================

FINAL_TEST_ROOT = (
    REPORTS_DIR
    / "final_test"
)

THRESHOLD_ROOT = (
    REPORTS_DIR
    / "threshold"
)

ABLATION_ROOT = (
    REPORTS_DIR
    / "ablation"
)

PLOT_ROOT = (
    REPORTS_DIR
    / "analysis"
    / "plots"
)


# =============================================================================
# HELPERS
# =============================================================================

def save_figure(
    fig,
    path: Path,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def load_final_predictions(
    target: str,
) -> pd.DataFrame:

    path = (
        FINAL_TEST_ROOT
        / target
        / "final_test_predictions.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Final TEST predictions not found:\n{path}\n\n"
            "Run final_test_evaluation.py first."
        )

    return pd.read_csv(path)


# =============================================================================
# 1. FINAL TEST PR-AUC
# =============================================================================

def plot_final_pr_auc():

    path = (
        FINAL_TEST_ROOT
        / "final_test_summary_calibrated.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Final TEST summary not found:\n{path}"
        )

    df = pd.read_csv(path)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        df["Target"],
        df["Calibrated_PR_AUC"],
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.set_ylabel(
        "PR-AUC"
    )

    ax.set_title(
        "Final Locked-Test PR-AUC"
    )

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    save_figure(
        fig,
        PLOT_ROOT
        / "final_test_pr_auc_comparison.png",
    )


# =============================================================================
# 2. FINAL TEST ROC-AUC
# =============================================================================

def plot_final_roc_auc():

    path = (
        FINAL_TEST_ROOT
        / "final_test_summary_calibrated.csv"
    )

    df = pd.read_csv(path)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        df["Target"],
        df["Calibrated_ROC_AUC"],
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.set_ylabel(
        "ROC-AUC"
    )

    ax.set_title(
        "Final Locked-Test ROC-AUC"
    )

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    save_figure(
        fig,
        PLOT_ROOT
        / "final_test_roc_auc_comparison.png",
    )


# =============================================================================
# 3. FINAL TEST F1
# =============================================================================

def plot_final_f1():

    path = (
        FINAL_TEST_ROOT
        / "final_test_summary_calibrated.csv"
    )

    df = pd.read_csv(path)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        df["Target"],
        df["F1"],
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.set_ylabel(
        "F1"
    )

    ax.set_title(
        "Final Locked-Test F1"
    )

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    save_figure(
        fig,
        PLOT_ROOT
        / "final_test_f1_comparison.png",
    )


# =============================================================================
# 4. FINAL PROBABILITY DISTRIBUTION
# =============================================================================

def plot_probability_distributions():

    for target in TARGETS:

        df = load_final_predictions(
            target
        )

        probability = (
            df[
                "CALIBRATED_PROBABILITY"
            ]
            .astype(float)
        )

        y = (
            df[target]
            .astype(int)
        )

        threshold = float(
            df[
                "SELECTED_THRESHOLD"
            ]
            .iloc[0]
        )

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        ax.hist(
            probability[y == 0],
            bins=30,
            alpha=0.6,
            label="Observed non-event",
        )

        ax.hist(
            probability[y == 1],
            bins=30,
            alpha=0.6,
            label="Observed event",
        )

        ax.axvline(
            threshold,
            linestyle="--",
            label=(
                f"Selected threshold = "
                f"{threshold:.3f}"
            ),
        )

        ax.set_xlabel(
            "Calibrated predicted probability"
        )

        ax.set_ylabel(
            "Count"
        )

        ax.set_title(
            f"Final TEST Probability Distribution | {target}"
        )

        ax.legend()

        save_figure(
            fig,
            PLOT_ROOT
            / target
            / "probability_distribution.png",
        )


# =============================================================================
# 5. THRESHOLD CURVE
# =============================================================================

def plot_threshold_curves():

    for target in TARGETS:

        curve_path = (
            THRESHOLD_ROOT
            / target
            / "threshold_curve.csv"
        )

        selected_path = (
            THRESHOLD_ROOT
            / target
            / "selected_threshold.csv"
        )

        if not curve_path.exists():
            continue

        if not selected_path.exists():
            continue

        curve = pd.read_csv(
            curve_path
        )

        selected = float(
            pd.read_csv(
                selected_path
            )[
                "Threshold"
            ].iloc[0]
        )

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        metric_columns = [
            "Precision",
            "Recall",
            "F1",
            "Balanced_Accuracy",
            "F2",
        ]

        for column in metric_columns:

            if column not in curve.columns:
                continue

            ax.plot(
                curve["Threshold"],
                curve[column],
                label=column,
            )

        ax.axvline(
            selected,
            linestyle="--",
            label=(
                f"Selected = {selected:.3f}"
            ),
        )

        ax.set_xlabel(
            "Decision threshold"
        )

        ax.set_ylabel(
            "Metric"
        )

        ax.set_ylim(
            0,
            1.05,
        )

        ax.set_title(
            f"Threshold Selection | {target}"
        )

        ax.legend()

        save_figure(
            fig,
            PLOT_ROOT
            / target
            / "threshold_selection.png",
        )


# =============================================================================
# 6. FINAL TEST ERROR TYPES
# =============================================================================

def plot_error_types():

    for target in TARGETS:

        df = load_final_predictions(
            target
        )

        counts = (
            df["ERROR_TYPE"]
            .value_counts()
            .reindex(
                [
                    "TP",
                    "FP",
                    "TN",
                    "FN",
                ],
                fill_value=0,
            )
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.bar(
            counts.index,
            counts.values,
        )

        ax.set_ylabel(
            "Number of observations"
        )

        ax.set_title(
            f"Final TEST Outcomes | {target}"
        )

        save_figure(
            fig,
            PLOT_ROOT
            / target
            / "error_type_counts.png",
        )


# =============================================================================
# 7. ERROR PROBABILITY DISTRIBUTION
# =============================================================================

def plot_error_probability():

    for target in TARGETS:

        df = load_final_predictions(
            target
        )

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        for error_type in [
            "TP",
            "FP",
            "TN",
            "FN",
        ]:

            values = (
                df.loc[
                    df["ERROR_TYPE"]
                    == error_type,
                    "CALIBRATED_PROBABILITY",
                ]
                .astype(float)
            )

            if values.empty:
                continue

            ax.hist(
                values,
                bins=25,
                alpha=0.45,
                label=error_type,
            )

        threshold = float(
            df[
                "SELECTED_THRESHOLD"
            ]
            .iloc[0]
        )

        ax.axvline(
            threshold,
            linestyle="--",
            label=(
                f"Threshold = {threshold:.3f}"
            ),
        )

        ax.set_xlabel(
            "Calibrated probability"
        )

        ax.set_ylabel(
            "Count"
        )

        ax.set_title(
            f"Final TEST Prediction Errors | {target}"
        )

        ax.legend()

        save_figure(
            fig,
            PLOT_ROOT
            / target
            / "error_probability_distribution.png",
        )


# =============================================================================
# 8. SUBGROUP PLOTS
# =============================================================================

def plot_subgroups():

    subgroup_root = (
        REPORTS_DIR
        / "analysis"
        / "subgroups"
    )

    metrics = [
        "PR_AUC",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1",
    ]

    for target in TARGETS:

        path = (
            subgroup_root
            / target
            / "subgroup_metrics.csv"
        )

        if not path.exists():
            continue

        df = pd.read_csv(
            path
        )

        if df.empty:
            continue

        for metric in metrics:

            if metric not in df.columns:
                continue

            plot_df = df[
                [
                    "Subgroup",
                    "Group",
                    metric,
                ]
            ].dropna()

            if plot_df.empty:
                continue

            labels = (
                plot_df["Subgroup"]
                .astype(str)
                + " = "
                + plot_df["Group"]
                .astype(str)
            )

            fig, ax = plt.subplots(
                figsize=(10, 8)
            )

            ax.barh(
                labels,
                plot_df[metric],
            )

            ax.set_xlim(
                0,
                1,
            )

            ax.set_xlabel(
                metric
            )

            ax.set_title(
                f"{metric} Across TEST Subgroups | {target}"
            )

            save_figure(
                fig,
                PLOT_ROOT
                / target
                / f"subgroup_{metric.lower()}.png",
            )


# =============================================================================
# 9. ABLATION
# =============================================================================

def plot_ablation():

    for target in TARGETS:

        path = (
            ABLATION_ROOT
            / target
            / "ablation_summary.csv"
        )

        if not path.exists():
            continue

        df = pd.read_csv(
            path
        )

        if df.empty:
            continue

        if "Experiment" not in df.columns:
            continue

        if "PR_AUC" not in df.columns:
            continue

        plot_df = (
            df.sort_values(
                "PR_AUC",
                ascending=True,
            )
        )

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        ax.barh(
            plot_df["Experiment"],
            plot_df["PR_AUC"],
        )

        ax.set_xlim(
            0,
            1,
        )

        ax.set_xlabel(
            "PR-AUC"
        )

        ax.set_title(
            f"Ablation Study | {target}"
        )

        save_figure(
            fig,
            PLOT_ROOT
            / target
            / "ablation_pr_auc.png",
        )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print(
        "FINAL ML ANALYSIS PLOTS"
    )
    print("=" * 80)

    plot_final_pr_auc()
    plot_final_roc_auc()
    plot_final_f1()

    plot_probability_distributions()
    plot_threshold_curves()

    plot_error_types()
    plot_error_probability()

    plot_subgroups()
    plot_ablation()

    print()
    print(
        f"All summary plots saved -> {PLOT_ROOT}"
    )

    print()
    print("=" * 80)
    print(
        "PLOT GENERATION COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
