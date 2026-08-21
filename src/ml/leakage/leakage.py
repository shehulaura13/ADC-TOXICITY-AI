from pathlib import Path

import pandas as pd

from src.utils.config import ML_DATA
from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
    TRAINABLE_TARGETS,
)


# ============================================================
# Columns that must NEVER be model predictors
# ============================================================

TARGET_COLUMNS = list(PREDICTION_TARGET_COLUMNS)

# Current-cycle outcomes.
# These may be clinically useful for analysis, but for our
# v1 next-cycle prediction model we do NOT use them directly.
CURRENT_OUTCOME_COLUMNS = [
    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
]

# Administrative / disposition variables that should not be
# model predictors.
ADMIN_COLUMNS = [
    "DSDECOD",
    "DSTERM",
    "DISCONTINUE",
    "COMPLETED",
]

# Variables known to be unusable / redundant for v1.
STRUCTURAL_EXCLUSIONS = [
    "CARDIAC_G3",
    "OTHER_G3",
    "NEXT_CARDIAC_G3",
    "NEXT_OTHER_G3",
    "TIME_SINCE_CARDIAC_G3",
    "TIME_SINCE_OTHER_G3",
    "PREV_CARDIAC_G3",
    "PREV_OTHER_G3",
    "CONSEC_CARDIAC_G3",
    "CONSEC_OTHER_G3",
    "N_CARDIAC_G3",
    "N_OTHER_G3",
    "CARDIAC_G3_LAST3",
    "OTHER_G3_LAST3",
]


# ============================================================
# Columns that require explicit timing review
# ============================================================

TIMING_REVIEW_COLUMNS = [
    "RECIST_RESPONSE",
    "RECIST_RESPONSE_STD",
    "PCT_CHANGE_FROM_BASELINE",
    "PD_FLAG",
    "ORR_FLAG",
    "EXDOSE",
    "EXDOSEKG",
    "EXDOSELVL",
    "TREATMENT_GIVEN",
    "DOSE_CHANGE",
    "DOSE_PCT_CHANGE",
    "DOSE_INTENSITY",
    "DOSE_DELAY",
    "CURRENT_TOXICITY",
]


# ============================================================
# Helper
# ============================================================

def _existing(columns, df):
    return [
        col
        for col in columns
        if col in df.columns
    ]


# ============================================================
# Direct target leakage
# ============================================================

def find_target_leakage(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for col in _existing(TARGET_COLUMNS, df):

        rows.append(
            {
                "column": col,
                "issue": "TARGET_COLUMN_PRESENT",
                "severity": "CRITICAL",
                "action": "EXCLUDE_FROM_X",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Current outcome leakage
# ============================================================

def find_current_outcome_leakage(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for col in _existing(
        CURRENT_OUTCOME_COLUMNS,
        df,
    ):

        rows.append(
            {
                "column": col,
                "issue": "CURRENT_OUTCOME",
                "severity": "REVIEW",
                "action": "EXCLUDE_FROM_V1_X",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Administrative leakage
# ============================================================

def find_admin_leakage(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for col in _existing(
        ADMIN_COLUMNS,
        df,
    ):

        rows.append(
            {
                "column": col,
                "issue": "ADMINISTRATIVE_VARIABLE",
                "severity": "REVIEW",
                "action": "EXCLUDE_FROM_X",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Structural exclusions
# ============================================================

def find_structural_exclusions(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for col in _existing(
        STRUCTURAL_EXCLUSIONS,
        df,
    ):

        rows.append(
            {
                "column": col,
                "issue": "STRUCTURAL_EXCLUSION",
                "severity": "REVIEW",
                "action": "EXCLUDE_FROM_V1_X",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Timing-sensitive variables
# ============================================================

def find_timing_review(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for col in _existing(
        TIMING_REVIEW_COLUMNS,
        df,
    ):

        rows.append(
            {
                "column": col,
                "issue": "TIMING_SENSITIVE",
                "severity": "MANUAL_REVIEW",
                "action": "VERIFY_AVAILABLE_AT_PREDICTION_TIME",
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PD / next-cycle audit
# ============================================================

def audit_pd_next_cycle(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "USUBJID",
        "CYCLE",
        "PD_FLAG",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            "PD audit missing required columns: "
            f"{missing}"
        )

    work = (
        df[
            [
                "USUBJID",
                "CYCLE",
                "PD_FLAG",
            ]
        ]
        .copy()
    )

    work = work.sort_values(
        [
            "USUBJID",
            "CYCLE",
        ]
    )

    # Does the exact next cycle exist?
    cycle_sets = (
        work.groupby("USUBJID")["CYCLE"]
        .apply(set)
    )

    work["HAS_NEXT_CYCLE"] = [
        (cycle + 1) in cycle_sets[usubjid]
        for usubjid, cycle
        in zip(
            work["USUBJID"],
            work["CYCLE"],
        )
    ]

    pd_rows = work[
        work["PD_FLAG"] == 1
    ].copy()

    if pd_rows.empty:

        return pd.DataFrame(
            columns=[
                "PD_ROWS",
                "PD_WITH_NEXT_CYCLE",
                "PD_WITHOUT_NEXT_CYCLE",
            ]
        )

    summary = pd.DataFrame(
        {
            "PD_ROWS": [
                len(pd_rows)
            ],
            "PD_WITH_NEXT_CYCLE": [
                int(
                    pd_rows[
                        "HAS_NEXT_CYCLE"
                    ].sum()
                )
            ],
            "PD_WITHOUT_NEXT_CYCLE": [
                int(
                    (~pd_rows[
                        "HAS_NEXT_CYCLE"
                    ]).sum()
                )
            ],
        }
    )

    return summary


# ============================================================
# Full leakage audit
# ============================================================

def run_leakage_audit(
    df: pd.DataFrame,
    dataset_name: str,
    output_path=None,
):

    print("=" * 70)
    print(
        f"LEAKAGE AUDIT: {dataset_name}"
    )
    print("=" * 70)

    reports = [
        find_target_leakage(df),
        find_current_outcome_leakage(df),
        find_admin_leakage(df),
        find_structural_exclusions(df),
        find_timing_review(df),
    ]

    reports = [
        report
        for report in reports
        if not report.empty
    ]

    if reports:

        report = pd.concat(
            reports,
            ignore_index=True,
        )

    else:

        report = pd.DataFrame(
            columns=[
                "column",
                "issue",
                "severity",
                "action",
            ]
        )

    print("\nPotential leakage / review columns:")

    if report.empty:

        print("None found.")

    else:

        print(
            report.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # PD audit
    # --------------------------------------------------------

    print("\nPD NEXT-CYCLE AUDIT")
    print("-" * 70)

    pd_summary = audit_pd_next_cycle(
        df
    )

    if pd_summary.empty:

        print(
            "No PD rows found."
        )

    else:

        print(
            pd_summary.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    if output_path is not None:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report.to_csv(
            output_path,
            index=False,
        )

        print(
            f"\nLeakage report saved -> "
            f"{output_path}"
        )

    return report, pd_summary


# ============================================================
# Pipeline entry point
# ============================================================

def run_leakage_audit_pipeline():

    datasets = {
        "TRAIN": ML_DATA / "train_features.csv",
        "CALIBRATION": ML_DATA / "calibration_features.csv",
        "TEST": ML_DATA / "test_features.csv",
    }

    all_reports = []

    for dataset_name, path in datasets.items():

        df = pd.read_csv(path)

        report, pd_summary = run_leakage_audit(
            df=df,
            dataset_name=dataset_name,
            output_path=(
                ML_DATA
                / f"{dataset_name.lower()}_leakage_report.csv"
            ),
        )

        if not report.empty:

            report = report.copy()

            report["dataset"] = (
                dataset_name
            )

            all_reports.append(
                report
            )

    if all_reports:

        combined = pd.concat(
            all_reports,
            ignore_index=True,
        )

    else:

        combined = pd.DataFrame()

    combined_path = (
        ML_DATA
        / "leakage_audit_all.csv"
    )

    combined.to_csv(
        combined_path,
        index=False,
    )

    print(
        "\nCombined leakage audit saved -> "
        f"{combined_path}"
    )

    return combined


if __name__ == "__main__":
    run_leakage_audit_pipeline()

