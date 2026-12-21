from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.frozen_preparation import (
    prepare_frozen_holdout,
)


MIN_ROWS = 30
MIN_POSITIVES = 3
MIN_NEGATIVES = 3


def age_group(age):

    if age < 50:
        return "<50"

    if age < 65:
        return "50-64"

    return "65+"


def evaluate_group(
    df,
):

    y = df["Y_TRUE"].to_numpy()

    probability = (
        df[
            "CALIBRATED_PROBABILITY"
        ]
        .to_numpy()
    )

    pred = (
        df["PREDICTED_CLASS"]
        .to_numpy()
    )

    positives = int(
        y.sum()
    )

    negatives = int(
        len(y) - positives
    )

    result = {
        "N_ROWS":
            int(len(df)),

        "N_PATIENTS":
            int(
                df[
                    "USUBJID"
                ].nunique()
            ),

        "N_POSITIVE":
            positives,

        "N_NEGATIVE":
            negatives,

        "PREVALENCE":
            float(
                y.mean()
            ),
    }

    if (
        len(df) < MIN_ROWS
        or positives < MIN_POSITIVES
        or negatives < MIN_NEGATIVES
    ):

        result.update({
            "PR_AUC":
                np.nan,

            "ROC_AUC":
                np.nan,

            "BRIER":
                np.nan,

            "SENSITIVITY":
                np.nan,

            "SPECIFICITY":
                np.nan,

            "STATUS":
                "INSUFFICIENT_EVENTS",
        })

        return result

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        )
        .ravel()
    )

    result.update({
        "PR_AUC":
            float(
                average_precision_score(
                    y,
                    probability,
                )
            ),

        "ROC_AUC":
            float(
                roc_auc_score(
                    y,
                    probability,
                )
            ),

        "BRIER":
            float(
                brier_score_loss(
                    y,
                    probability,
                )
            ),

        "SENSITIVITY":
            float(
                tp / (tp + fn)
            )
            if (tp + fn)
            else np.nan,

        "SPECIFICITY":
            float(
                tn / (tn + fp)
            )
            if (tn + fp)
            else np.nan,

        "STATUS":
            "EVALUATED",
    })

    return result


def run_target(
    target: str,
):

    data = prepare_frozen_holdout(
        target=target,
        filename="test_observed.csv",
        dataset_name="SUBGROUP_TEST",
    )

    model_dir = (
        data["package"][
            "model_dir"
        ]
    )

    calibrator = joblib.load(
        model_dir
        / "calibrator.joblib"
    )

    threshold = float(
        joblib.load(
            model_dir
            / "threshold.joblib"
        )
    )

    probability = (
        calibrator
        .predict_proba(
            data[
                "X_processed"
            ]
        )[:, 1]
    )

    working = (
        data["df"]
        .copy()
        .reset_index(drop=True)
    )

    working[
        "Y_TRUE"
    ] = data["y"]

    working[
        "CALIBRATED_PROBABILITY"
    ] = probability

    working[
        "PREDICTED_CLASS"
    ] = (
        probability
        >= threshold
    ).astype(int)

    working[
        "AGE_GROUP"
    ] = working[
        "AGE"
    ].apply(
        age_group
    )

    subgroup_variables = [
        "SEX",
        "AGE_GROUP",
        "ECOG",
        "LIVER_METS",
        "PRIOR_LINES",
    ]

    rows = []

    for variable in (
        subgroup_variables
    ):

        if variable not in (
            working.columns
        ):
            continue

        for value, group in (
            working.groupby(
                variable,
                dropna=False,
            )
        ):

            metrics = (
                evaluate_group(
                    group
                )
            )

            rows.append({
                "TARGET":
                    target,

                "SUBGROUP_VARIABLE":
                    variable,

                "SUBGROUP_VALUE":
                    str(value),

                **metrics,
            })

    result = pd.DataFrame(
        rows
    )

    output_dir = (
        REPORTS_DIR
        / "analysis"
        / "subgroups"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_dir
        / "subgroup_performance.csv",
        index=False,
    )

    print()
    print("=" * 80)
    print(
        f"SUBGROUP ANALYSIS | {target}"
    )
    print("=" * 80)

    print(
        result.to_string(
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

