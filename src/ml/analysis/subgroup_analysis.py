from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ml.analysis._common import (
    TARGETS,
    get_analysis_dir,
    load_population,
    get_model_dir,
)

from src.utils.config import REPORTS_DIR


# =============================================================================
# SAFE METRICS
# =============================================================================

def safe_roc_auc(
    y_true,
    y_prob,
):

    if len(
        np.unique(y_true)
    ) < 2:

        return np.nan

    return float(
        roc_auc_score(
            y_true,
            y_prob,
        )
    )


def safe_pr_auc(
    y_true,
    y_prob,
):

    if int(np.sum(y_true)) == 0:

        return np.nan

    return float(
        average_precision_score(
            y_true,
            y_prob,
        )
    )


def calculate_metrics(
    y_true,
    y_prob,
    y_pred,
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    y_prob = np.asarray(
        y_prob
    ).astype(float)

    y_pred = np.asarray(
        y_pred
    ).astype(int)

    n = len(y_true)

    if n == 0:

        return {
            "N": 0,
            "Events": 0,
            "Event_Rate": np.nan,
            "ROC_AUC": np.nan,
            "PR_AUC": np.nan,
            "Sensitivity": np.nan,
            "Specificity": np.nan,
            "Precision": np.nan,
            "F1": np.nan,
            "Balanced_Accuracy": np.nan,
        }

    tn = np.sum(
        (y_true == 0)
        & (y_pred == 0)
    )

    fp = np.sum(
        (y_true == 0)
        & (y_pred == 1)
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else np.nan
    )

    return {
        "N": int(n),

        "Events": int(
            y_true.sum()
        ),

        "Event_Rate": float(
            y_true.mean()
        ),

        "ROC_AUC": safe_roc_auc(
            y_true,
            y_prob,
        ),

        "PR_AUC": safe_pr_auc(
            y_true,
            y_prob,
        ),

        "Sensitivity": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Specificity": float(
            specificity
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Balanced_Accuracy": (
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            )
            if len(
                np.unique(y_true)
            ) >= 2
            else np.nan
        ),
    }


# =============================================================================
# SUBGROUP DEFINITIONS
# =============================================================================

def create_subgroups(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    numeric_columns = [
        "AGE",
        "ALB",
        "ANC",
        "PLAT",
        "ECOG",
        "PRIOR_LINES",
        "CYCLE",
    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    # -------------------------------------------------------------------------
    # AGE
    # -------------------------------------------------------------------------

    if "AGE" in df.columns:

        df["AGE_GROUP"] = pd.cut(
            df["AGE"],
            bins=[
                -np.inf,
                50,
                65,
                np.inf,
            ],
            labels=[
                "<=50",
                "51-65",
                ">65",
            ],
            include_lowest=True,
        )

    # -------------------------------------------------------------------------
    # SEX
    # -------------------------------------------------------------------------

    if "SEX" in df.columns:

        df["SEX_GROUP"] = (
            df["SEX"]
            .astype("string")
            .str.upper()
            .replace(
                {
                    "NAN": pd.NA,
                    "NONE": pd.NA,
                    "": pd.NA,
                }
            )
        )

    # -------------------------------------------------------------------------
    # ALBUMIN
    # -------------------------------------------------------------------------

    if "ALB" in df.columns:

        df["ALB_GROUP"] = np.where(
            df["ALB"] < 3.5,
            "<3.5",
            ">=3.5",
        )

        df.loc[
            df["ALB"].isna(),
            "ALB_GROUP",
        ] = pd.NA

    # -------------------------------------------------------------------------
    # ANC
    # -------------------------------------------------------------------------

    if "ANC" in df.columns:

        df["ANC_GROUP"] = pd.cut(
            df["ANC"],
            bins=[
                -np.inf,
                1.5,
                2.5,
                np.inf,
            ],
            labels=[
                "<1.5",
                "1.5-2.5",
                ">2.5",
            ],
            include_lowest=True,
        )

    # -------------------------------------------------------------------------
    # PLATELETS
    # -------------------------------------------------------------------------

    if "PLAT" in df.columns:

        df["PLAT_GROUP"] = pd.cut(
            df["PLAT"],
            bins=[
                -np.inf,
                100,
                150,
                np.inf,
            ],
            labels=[
                "<100",
                "100-150",
                ">150",
            ],
            include_lowest=True,
        )

    # -------------------------------------------------------------------------
    # ECOG
    # -------------------------------------------------------------------------

    if "ECOG" in df.columns:

        df["ECOG_GROUP"] = np.where(
            df["ECOG"] <= 1,
            "0-1",
            ">=2",
        )

        df.loc[
            df["ECOG"].isna(),
            "ECOG_GROUP",
        ] = pd.NA

    # -------------------------------------------------------------------------
    # PRIOR LINES
    # -------------------------------------------------------------------------

    if "PRIOR_LINES" in df.columns:

        df["PRIOR_LINES_GROUP"] = np.where(
            df["PRIOR_LINES"] <= 1,
            "0-1",
            ">1",
        )

        df.loc[
            df["PRIOR_LINES"].isna(),
            "PRIOR_LINES_GROUP",
        ] = pd.NA

    # -------------------------------------------------------------------------
    # CYCLE
    # -------------------------------------------------------------------------

    if "CYCLE" in df.columns:

        df["CYCLE_GROUP"] = pd.cut(
            df["CYCLE"],
            bins=[
                -0.1,
                3,
                6,
                np.inf,
            ],
            labels=[
                "0-3",
                "4-6",
                ">6",
            ],
            include_lowest=True,
        )

    return df


# =============================================================================
# LOAD FINAL PREDICTIONS
# =============================================================================

def load_final_predictions(
    target: str,
) -> pd.DataFrame:

    path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "final_test_predictions.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Final TEST predictions not found:\n{path}\n\n"
            "Run final_test_evaluation.py first."
        )

    df = pd.read_csv(path)

    required = [
        "USUBJID",
        "CYCLE",
        target,
        "CALIBRATED_PROBABILITY",
        "SELECTED_THRESHOLD",
        "PREDICTED_CLASS",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{target}: missing final prediction columns: "
            f"{missing}"
        )

    return df


# =============================================================================
# VALIDATE FINAL PREDICTIONS
# =============================================================================

def validate_final_predictions(
    prediction_df: pd.DataFrame,
    target: str,
) -> float:

    threshold = float(
        prediction_df[
            "SELECTED_THRESHOLD"
        ].iloc[0]
    )

    threshold_artifact = joblib.load(
        get_model_dir(target)
        / "threshold.joblib"
    )

    artifact_threshold = float(
        threshold_artifact["threshold"]
    )

    if not np.isclose(
        threshold,
        artifact_threshold,
    ):

        raise ValueError(
            f"{target}: final prediction threshold "
            "does not match threshold.joblib."
        )

    probability = (
        prediction_df[
            "CALIBRATED_PROBABILITY"
        ]
        .astype(float)
        .to_numpy()
    )

    predicted_class = (
        prediction_df[
            "PREDICTED_CLASS"
        ]
        .astype(int)
        .to_numpy()
    )

    expected_class = (
        probability >= threshold
    ).astype(int)

    if not np.array_equal(
        predicted_class,
        expected_class,
    ):

        raise ValueError(
            f"{target}: final PREDICTED_CLASS does not "
            "match calibrated probability + threshold."
        )

    return threshold


# =============================================================================
# RUN SUBGROUP ANALYSIS
# =============================================================================

def run_subgroup_analysis(
    target: str,
):

    prediction_df = (
        load_final_predictions(
            target
        )
    )

    threshold = (
        validate_final_predictions(
            prediction_df,
            target,
        )
    )

    # -------------------------------------------------------------------------
    # Load the eligible TEST population containing subgroup variables.
    # -------------------------------------------------------------------------

    test_df = load_population(
        "test_final.csv"
    )

    subgroup_df = create_subgroups(
        test_df
    )

    # -------------------------------------------------------------------------
    # Merge final prediction artifact with subgroup variables.
    # -------------------------------------------------------------------------

    keys = [
        "USUBJID",
        "CYCLE",
    ]

    if not subgroup_df[keys].duplicated().any():

        merged = prediction_df.merge(
            subgroup_df,
            on=keys,
            how="left",
            suffixes=(
                "",
                "_TEST",
            ),
            validate="one_to_one",
        )

    else:

        raise ValueError(
            f"{target}: duplicate USUBJID/CYCLE keys "
            "in TEST population."
        )

    if len(merged) != len(
        prediction_df
    ):

        raise ValueError(
            f"{target}: subgroup merge changed "
            "the number of prediction rows."
        )

    y = (
        merged[target]
        .astype(int)
        .to_numpy()
    )

    probability = (
        merged[
            "CALIBRATED_PROBABILITY"
        ]
        .astype(float)
        .to_numpy()
    )

    predicted_class = (
        merged[
            "PREDICTED_CLASS"
        ]
        .astype(int)
        .to_numpy()
    )

    subgroup_columns = [
        "AGE_GROUP",
        "SEX_GROUP",
        "ALB_GROUP",
        "ANC_GROUP",
        "PLAT_GROUP",
        "ECOG_GROUP",
        "PRIOR_LINES_GROUP",
        "CYCLE_GROUP",
    ]

    rows = []

    for column in subgroup_columns:

        if column not in merged.columns:
            continue

        for level in (
            merged[column]
            .dropna()
            .unique()
        ):

            mask = (
                merged[column]
                == level
            ).to_numpy()

            # Keep subgroup minimum of 20 observations.
            if mask.sum() < 20:
                continue

            result = calculate_metrics(
                y[mask],
                probability[mask],
                predicted_class[mask],
            )

            rows.append(
                {
                    "Target": target,
                    "Subgroup": column,
                    "Group": str(level),
                    "Threshold": threshold,
                    **result,
                }
            )

    report = pd.DataFrame(
        rows
    )

    output_dir = get_analysis_dir(
        "subgroups",
        target,
    )

    report.to_csv(
        output_dir
        / "subgroup_metrics.csv",
        index=False,
    )

    # Also save the merged analysis dataset.
    merged.to_csv(
        output_dir
        / "subgroup_prediction_dataset.csv",
        index=False,
    )

    print()
    print("=" * 80)
    print(
        f"FINAL TEST SUBGROUP ANALYSIS | {target}"
    )
    print("=" * 80)

    print(
        f"Threshold: {threshold:.4f}"
    )

    print()

    if report.empty:

        print(
            "No subgroup met the minimum N=20 criterion."
        )

    else:

        print(
            report.to_string(
                index=False
            )
        )

    print()

    print(
        f"Saved -> {output_dir}"
    )

    return report


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print(
        "LOCKED TEST SUBGROUP ANALYSIS"
    )
    print("=" * 80)

    for target in TARGETS:

        run_subgroup_analysis(
            target
        )


if __name__ == "__main__":
    main()
