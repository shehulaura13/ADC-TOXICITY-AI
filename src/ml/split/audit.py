from __future__ import annotations

import pandas as pd

from src.utils.config import (
    DATA_QUALITY_REPORTS,
    ML_DATA,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


SPLIT_FILES = {
    "TRAIN": "train_observed.csv",
    "CALIBRATION": (
        "calibration_observed.csv"
    ),
    "TEST": "test_observed.csv",
}


# ============================================================
# LOAD
# ============================================================

def load_splits() -> dict[str, pd.DataFrame]:

    result = {}

    for name, filename in (
        SPLIT_FILES.items()
    ):

        path = (
            ML_DATA
            / filename
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Split dataset not found: "
                f"{path}"
            )

        result[name] = pd.read_csv(
            path
        )

    return result


# ============================================================
# SPLIT SUMMARY
# ============================================================

def build_split_summary(
    splits: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    rows = []

    for name, df in (
        splits.items()
    ):

        rows.append(
            {
                "SPLIT": name,
                "N_ROWS": len(df),
                "N_PATIENTS": (
                    df["USUBJID"]
                    .nunique()
                ),
                "MIN_CYCLE": (
                    int(
                        df["CYCLE"].min()
                    )
                ),
                "MAX_CYCLE": (
                    int(
                        df["CYCLE"].max()
                    )
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# TARGET DISTRIBUTION
# ============================================================

def build_target_distribution(
    splits: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    rows = []

    for name, df in (
        splits.items()
    ):

        for target in (
            PREDICTION_TARGET_COLUMNS
        ):

            patient_positive = (
                df
                .groupby(
                    "USUBJID"
                )[target]
                .max()
            )

            rows.append(
                {
                    "SPLIT": name,
                    "TARGET": target,
                    "N_ROWS": len(df),
                    "POSITIVE_ROWS": int(
                        df[target].sum()
                    ),
                    "ROW_PREVALENCE": (
                        float(
                            df[target]
                            .mean()
                        )
                    ),
                    "N_PATIENTS": (
                        df["USUBJID"]
                        .nunique()
                    ),
                    "POSITIVE_PATIENTS": int(
                        patient_positive.sum()
                    ),
                    "PATIENT_PREVALENCE": (
                        float(
                            patient_positive
                            .mean()
                        )
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PATIENT OVERLAP
# ============================================================

def build_overlap_report(
    splits: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    patient_sets = {
        name: set(
            df["USUBJID"]
            .unique()
        )
        for name, df
        in splits.items()
    }

    comparisons = [
        (
            "TRAIN",
            "CALIBRATION",
        ),
        (
            "TRAIN",
            "TEST",
        ),
        (
            "CALIBRATION",
            "TEST",
        ),
    ]

    rows = []

    for left, right in comparisons:

        overlap = (
            patient_sets[left]
            & patient_sets[right]
        )

        rows.append(
            {
                "SPLIT_A": left,
                "SPLIT_B": right,
                "N_OVERLAPPING_PATIENTS": (
                    len(overlap)
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# VALIDATE AUDIT
# ============================================================

def _validate_audit(
    overlap: pd.DataFrame,
    targets: pd.DataFrame,
) -> None:

    if (
        overlap[
            "N_OVERLAPPING_PATIENTS"
        ]
        > 0
    ).any():
        raise ValueError(
            "Patient overlap detected."
        )

    holdout = targets[
        targets["SPLIT"].isin(
            [
                "CALIBRATION",
                "TEST",
            ]
        )
    ]

    if (
        holdout["POSITIVE_PATIENTS"]
        == 0
    ).any():

        bad = holdout.loc[
            holdout[
                "POSITIVE_PATIENTS"
            ]
            == 0,
            [
                "SPLIT",
                "TARGET",
            ],
        ]

        raise ValueError(
            "Holdout split contains "
            "an endpoint with zero "
            "positive patients:\n"
            f"{bad.to_string(index=False)}"
        )


# ============================================================
# PIPELINE
# ============================================================

def run_split_audit() -> None:

    print(
        "\n=== Split integrity audit ==="
    )

    splits = load_splits()

    summary = (
        build_split_summary(
            splits
        )
    )

    targets = (
        build_target_distribution(
            splits
        )
    )

    overlap = (
        build_overlap_report(
            splits
        )
    )

    _validate_audit(
        overlap,
        targets,
    )

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        DATA_QUALITY_REPORTS
        / "split_summary.csv",
        index=False,
    )

    targets.to_csv(
        DATA_QUALITY_REPORTS
        / "target_distribution.csv",
        index=False,
    )

    overlap.to_csv(
        DATA_QUALITY_REPORTS
        / "patient_overlap.csv",
        index=False,
    )

    print("\nSplit summary:")
    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nTarget distribution:"
    )

    display = targets.copy()

    display["ROW_PREVALENCE"] = (
        display["ROW_PREVALENCE"]
        .map(
            lambda x: f"{x:.3%}"
        )
    )

    display[
        "PATIENT_PREVALENCE"
    ] = (
        display[
            "PATIENT_PREVALENCE"
        ]
        .map(
            lambda x: f"{x:.3%}"
        )
    )

    print(
        display.to_string(
            index=False
        )
    )

    print(
        "\n✓ Patient overlap = 0"
    )

    print(
        "✓ All calibration/test "
        "endpoints contain positive patients"
    )


if __name__ == "__main__":
    run_split_audit()
