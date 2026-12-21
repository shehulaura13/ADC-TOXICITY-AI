from __future__ import annotations

import json

import pandas as pd

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


def error_type(
    row,
):

    if (
        row["Y_TRUE"] == 1
        and
        row["PREDICTED_CLASS"] == 1
    ):
        return "TRUE_POSITIVE"

    if (
        row["Y_TRUE"] == 0
        and
        row["PREDICTED_CLASS"] == 0
    ):
        return "TRUE_NEGATIVE"

    if (
        row["Y_TRUE"] == 1
        and
        row["PREDICTED_CLASS"] == 0
    ):
        return "FALSE_NEGATIVE"

    return "FALSE_POSITIVE"


def run_target(
    target: str,
):

    predictions_path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "predictions.csv"
    )

    if not predictions_path.exists():
        raise FileNotFoundError(
            predictions_path
        )

    df = pd.read_csv(
        predictions_path
    )

    df[
        "ERROR_TYPE"
    ] = df.apply(
        error_type,
        axis=1,
    )

    df[
        "DISTANCE_FROM_THRESHOLD"
    ] = abs(
        df[
            "CALIBRATED_PROBABILITY"
        ]
        -
        df["THRESHOLD"]
    )

    output_dir = (
        REPORTS_DIR
        / "analysis"
        / "errors"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = (
        df["ERROR_TYPE"]
        .value_counts()
        .rename_axis(
            "ERROR_TYPE"
        )
        .reset_index(
            name="COUNT"
        )
    )

    summary[
        "PERCENT"
    ] = (
        100
        * summary["COUNT"]
        / len(df)
    )

    summary.to_csv(
        output_dir
        / "error_summary.csv",
        index=False,
    )

    # All misclassified observations.
    errors = df[
        df["ERROR_TYPE"]
        .isin([
            "FALSE_NEGATIVE",
            "FALSE_POSITIVE",
        ])
    ].copy()

    errors.to_csv(
        output_dir
        / "misclassified_rows.csv",
        index=False,
    )

    # Most confident false negatives.
    false_negatives = (
        df[
            df["ERROR_TYPE"]
            == "FALSE_NEGATIVE"
        ]
        .sort_values(
            "CALIBRATED_PROBABILITY",
            ascending=True,
        )
    )

    false_negatives.to_csv(
        output_dir
        / "false_negatives.csv",
        index=False,
    )

    # Most confident false positives.
    false_positives = (
        df[
            df["ERROR_TYPE"]
            == "FALSE_POSITIVE"
        ]
        .sort_values(
            "CALIBRATED_PROBABILITY",
            ascending=False,
        )
    )

    false_positives.to_csv(
        output_dir
        / "false_positives.csv",
        index=False,
    )

    uncertainty = (
        df.groupby(
            "UNCERTAINTY_STATE"
        )
        .agg(
            N=(
                "Y_TRUE",
                "size",
            ),
            POSITIVES=(
                "Y_TRUE",
                "sum",
            ),
        )
        .reset_index()
    )

    uncertainty[
        "PREVALENCE"
    ] = (
        uncertainty[
            "POSITIVES"
        ]
        /
        uncertainty["N"]
    )

    uncertainty.to_csv(
        output_dir
        / "errors_by_uncertainty_state.csv",
        index=False,
    )

    print()
    print("=" * 80)
    print(
        f"ERROR ANALYSIS | {target}"
    )
    print("=" * 80)

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        f"\nFalse negatives: "
        f"{len(false_negatives)}"
    )

    print(
        f"False positives: "
        f"{len(false_positives)}"
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):
        run_target(target)


if __name__ == "__main__":
    main()

