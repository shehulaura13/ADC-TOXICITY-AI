from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import (
    ML_DATA,
    RANDOM_SEED,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)


TRAIN_FRACTION = 0.70
CALIBRATION_FRACTION = 0.15
TEST_FRACTION = 0.15

N_CANDIDATE_SPLITS = 2000


# ============================================================
# PATIENT SUMMARY
# ============================================================

def build_patient_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "USUBJID",
        *PREDICTION_TARGET_COLUMNS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Split input is missing columns: "
            f"{sorted(missing)}"
        )

    aggregations = {}

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        aggregations[
            f"{target}_EVER"
        ] = (
            target,
            "max",
        )

        aggregations[
            f"{target}_COUNT"
        ] = (
            target,
            "sum",
        )

    summary = (
        df
        .groupby(
            "USUBJID",
            as_index=False,
        )
        .agg(
            N_ROWS=(
                "USUBJID",
                "size",
            ),
            **aggregations,
        )
    )

    return summary


# ============================================================
# SPLIT SCORE
# ============================================================

def _distribution_score(
    patient_summary: pd.DataFrame,
    assignments: pd.Series,
) -> float:

    overall = {}

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        overall[target] = (
            patient_summary[
                f"{target}_EVER"
            ].mean()
        )

    score = 0.0

    expected_fractions = {
        "TRAIN": TRAIN_FRACTION,
        "CALIBRATION": (
            CALIBRATION_FRACTION
        ),
        "TEST": TEST_FRACTION,
    }

    n_patients = len(
        patient_summary
    )

    for split_name, fraction in (
        expected_fractions.items()
    ):

        mask = (
            assignments
            == split_name
        )

        split = (
            patient_summary
            .loc[mask]
        )

        if split.empty:
            return float("inf")

        # Patient-count balance
        observed_fraction = (
            len(split)
            / n_patients
        )

        score += (
            observed_fraction
            - fraction
        ) ** 2

        # Endpoint balance
        for target in (
            PREDICTION_TARGET_COLUMNS
        ):

            split_prevalence = (
                split[
                    f"{target}_EVER"
                ].mean()
            )

            score += (
                split_prevalence
                - overall[target]
            ) ** 2

            # Strong penalty if a holdout split
            # completely loses a positive endpoint.
            positives = int(
                split[
                    f"{target}_EVER"
                ].sum()
            )

            if (
                split_name
                in {
                    "CALIBRATION",
                    "TEST",
                }
                and positives == 0
            ):
                score += 1000.0

    return float(score)


# ============================================================
# CANDIDATE ASSIGNMENT
# ============================================================

def _candidate_assignment(
    n_patients: int,
    rng: np.random.Generator,
) -> np.ndarray:

    indices = rng.permutation(
        n_patients
    )

    n_train = int(
        round(
            n_patients
            * TRAIN_FRACTION
        )
    )

    n_calibration = int(
        round(
            n_patients
            * CALIBRATION_FRACTION
        )
    )

    assignments = np.empty(
        n_patients,
        dtype=object,
    )

    assignments[
        indices[:n_train]
    ] = "TRAIN"

    cal_end = (
        n_train
        + n_calibration
    )

    assignments[
        indices[n_train:cal_end]
    ] = "CALIBRATION"

    assignments[
        indices[cal_end:]
    ] = "TEST"

    return assignments


# ============================================================
# FIND BEST SPLIT
# ============================================================

def create_patient_assignments(
    patient_summary: pd.DataFrame,
) -> pd.DataFrame:

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    best_score = float("inf")
    best_assignments = None

    for _ in range(
        N_CANDIDATE_SPLITS
    ):

        candidate = (
            _candidate_assignment(
                len(patient_summary),
                rng,
            )
        )

        candidate_series = pd.Series(
            candidate,
            index=patient_summary.index,
        )

        score = _distribution_score(
            patient_summary,
            candidate_series,
        )

        if score < best_score:

            best_score = score
            best_assignments = (
                candidate.copy()
            )

    if best_assignments is None:
        raise RuntimeError(
            "Unable to create patient split."
        )

    manifest = (
        patient_summary[
            ["USUBJID"]
        ]
        .copy()
    )

    manifest["SPLIT"] = (
        best_assignments
    )

    return manifest


# ============================================================
# APPLY MANIFEST
# ============================================================

def apply_split_manifest(
    df: pd.DataFrame,
    manifest: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    merged = df.merge(
        manifest,
        on="USUBJID",
        how="left",
        validate="many_to_one",
    )

    if merged["SPLIT"].isna().any():
        raise ValueError(
            "Some patients were not assigned "
            "to a split."
        )

    result = {}

    for split_name in [
        "TRAIN",
        "CALIBRATION",
        "TEST",
    ]:

        result[split_name] = (
            merged.loc[
                merged["SPLIT"]
                == split_name
            ]
            .drop(
                columns=["SPLIT"]
            )
            .sort_values(
                ["USUBJID", "CYCLE"]
            )
            .reset_index(drop=True)
        )

    return result


# ============================================================
# VALIDATION
# ============================================================

def _validate_split_integrity(
    splits: dict[str, pd.DataFrame],
) -> None:

    patient_sets = {
        name: set(
            df["USUBJID"]
            .unique()
        )
        for name, df
        in splits.items()
    }

    if (
        patient_sets["TRAIN"]
        & patient_sets[
            "CALIBRATION"
        ]
    ):
        raise ValueError(
            "Patient overlap between "
            "TRAIN and CALIBRATION."
        )

    if (
        patient_sets["TRAIN"]
        & patient_sets["TEST"]
    ):
        raise ValueError(
            "Patient overlap between "
            "TRAIN and TEST."
        )

    if (
        patient_sets["CALIBRATION"]
        & patient_sets["TEST"]
    ):
        raise ValueError(
            "Patient overlap between "
            "CALIBRATION and TEST."
        )

    for name, df in splits.items():

        if df.duplicated(
            ["USUBJID", "CYCLE"]
        ).any():
            raise ValueError(
                f"{name}: duplicate "
                "patient-cycle rows."
            )


# ============================================================
# PIPELINE
# ============================================================

def create_data_splits() -> dict[str, pd.DataFrame]:

    print(
        "\n=== Patient-level "
        "outcome-aware split ==="
    )

    input_path = (
        ML_DATA
        / "observed_with_targets.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Target dataset not found: "
            f"{input_path}"
        )

    df = pd.read_csv(
        input_path
    )

    patient_summary = (
        build_patient_summary(
            df
        )
    )

    manifest = (
        create_patient_assignments(
            patient_summary
        )
    )

    splits = apply_split_manifest(
        df,
        manifest,
    )

    _validate_split_integrity(
        splits
    )

    ML_DATA.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        ML_DATA
        / "split_manifest.csv",
        index=False,
    )

    paths = {
        "TRAIN": (
            ML_DATA
            / "train_observed.csv"
        ),
        "CALIBRATION": (
            ML_DATA
            / "calibration_observed.csv"
        ),
        "TEST": (
            ML_DATA
            / "test_observed.csv"
        ),
    }

    for name, split_df in (
        splits.items()
    ):

        split_df.to_csv(
            paths[name],
            index=False,
        )

        print(
            f"{name:12s} | "
            f"patients="
            f"{split_df['USUBJID'].nunique():4d} | "
            f"rows={len(split_df):6,d}"
        )

    print(
        "\nSaved patient split manifest."
    )

    return splits


if __name__ == "__main__":
    create_data_splits()

