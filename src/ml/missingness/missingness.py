import numpy as np
import pandas as pd

from src.utils.config import (
    DATA_QUALITY_REPORTS,
    ML_DATA,
    RANDOM_SEED,
)

from src.utils.constants import (
    MISSINGNESS_CONFIG,
)


# ============================================================
# IO
# ============================================================

def load_ml_master() -> pd.DataFrame:

    path = ML_DATA / "ml_master.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"ML master dataset not found: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# MCAR
# ============================================================

def inject_mcar(
    df: pd.DataFrame,
    column: str,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:

    if column not in df.columns:
        raise ValueError(
            f"Missingness column not found: {column}"
        )

    if not 0 <= missing_rate <= 1:
        raise ValueError(
            f"Invalid missingness rate for "
            f"{column}: {missing_rate}"
        )

    result = df.copy()

    eligible = result.index[
        result[column].notna()
    ]

    n_missing = int(
        round(
            len(eligible)
            * missing_rate
        )
    )

    if n_missing == 0:
        return result

    selected = rng.choice(
        eligible.to_numpy(),
        size=n_missing,
        replace=False,
    )

    result.loc[
        selected,
        column,
    ] = np.nan

    return result


# ============================================================
# PATIENT-LEVEL MISSINGNESS
# ============================================================

def inject_patient_level_missingness(
    df: pd.DataFrame,
    column: str,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:

    if column not in df.columns:
        raise ValueError(
            f"Missingness column not found: {column}"
        )

    result = df.copy()

    patients = (
        result.loc[
            result[column].notna(),
            "USUBJID",
        ]
        .drop_duplicates()
        .to_numpy()
    )

    n_missing = int(
        round(
            len(patients)
            * missing_rate
        )
    )

    if n_missing == 0:
        return result

    selected_patients = rng.choice(
        patients,
        size=n_missing,
        replace=False,
    )

    result.loc[
        result["USUBJID"].isin(
            selected_patients
        ),
        column,
    ] = np.nan

    return result


# ============================================================
# CONDITIONAL MISSINGNESS
# ============================================================

def inject_conditional_missingness(
    df: pd.DataFrame,
    column: str,
    condition: pd.Series,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:

    if column not in df.columns:
        raise ValueError(
            f"Missingness column not found: {column}"
        )

    if len(condition) != len(df):
        raise ValueError(
            "Missingness condition length does not "
            "match dataframe."
        )

    if not 0 <= missing_rate <= 1:
        raise ValueError(
            f"Invalid missingness rate for "
            f"{column}: {missing_rate}"
        )

    result = df.copy()

    eligible = result.index[
        condition
        & result[column].notna()
    ]

    n_missing = int(
        round(
            len(eligible)
            * missing_rate
        )
    )

    if n_missing == 0:
        return result

    selected = rng.choice(
        eligible.to_numpy(),
        size=n_missing,
        replace=False,
    )

    result.loc[
        selected,
        column,
    ] = np.nan

    return result


# ============================================================
# REPORT
# ============================================================

def build_missingness_report(
    original: pd.DataFrame,
    observed: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for column in observed.columns:

        original_missing = int(
            original[column].isna().sum()
        )

        observed_missing = int(
            observed[column].isna().sum()
        )

        rows.append(
            {
                "VARIABLE": column,
                "N_ROWS": len(observed),
                "N_MISSING_BEFORE": (
                    original_missing
                ),
                "N_MISSING_AFTER": (
                    observed_missing
                ),
                "N_INJECTED": (
                    observed_missing
                    - original_missing
                ),
                "PCT_MISSING_AFTER": round(
                    observed[column]
                    .isna()
                    .mean()
                    * 100,
                    3,
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "PCT_MISSING_AFTER",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ============================================================
# VALIDATION
# ============================================================

def _validate_missingness(
    original: pd.DataFrame,
    observed: pd.DataFrame,
) -> None:

    key = [
        "USUBJID",
        "CYCLE",
    ]

    if len(original) != len(observed):
        raise ValueError(
            "Missingness injection changed row count."
        )

    for column in key:

        if column not in observed.columns:
            raise ValueError(
                f"Missing required key column: {column}"
            )

        if observed[column].isna().any():
            raise ValueError(
                f"Key column contains missing values: "
                f"{column}"
            )

        if not original[column].equals(
            observed[column]
        ):
            raise ValueError(
                f"Missingness injection changed "
                f"{column}."
            )

    if observed.duplicated(key).any():
        raise ValueError(
            "Duplicate patient-cycle rows detected."
        )

    for column in MISSINGNESS_CONFIG:

        if column not in observed.columns:
            raise ValueError(
                f"Configured missingness variable "
                f"not found: {column}"
            )


# ============================================================
# PIPELINE
# ============================================================

def inject_missingness() -> pd.DataFrame:

    print(
        "\n=== Synthetic observation "
        "missingness ==="
    )

    original = load_ml_master()

    observed = original.copy()

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # --------------------------------------------------------
    # Row-level MCAR
    #
    # ECOG and LVEF are handled separately.
    # --------------------------------------------------------

    for column, rate in (
        MISSINGNESS_CONFIG.items()
    ):

        if column in {
            "ECOG",
            "LVEF",
        }:
            continue

        observed = inject_mcar(
            observed,
            column=column,
            missing_rate=rate,
            rng=rng,
        )

    # --------------------------------------------------------
    # ECOG
    #
    # ECOG is baseline/patient-level in this project.
    # Selected subjects therefore have ECOG missing
    # across all their longitudinal rows.
    # --------------------------------------------------------

    observed = (
        inject_patient_level_missingness(
            observed,
            column="ECOG",
            missing_rate=(
                MISSINGNESS_CONFIG["ECOG"]
            ),
            rng=rng,
        )
    )

    # --------------------------------------------------------
    # LVEF
    #
    # Preserve baseline and Cycle 1.
    # Simulate reduced observation frequency later.
    # --------------------------------------------------------

    observed = (
        inject_conditional_missingness(
            observed,
            column="LVEF",
            condition=(
                observed["CYCLE"] > 1
            ),
            missing_rate=(
                MISSINGNESS_CONFIG["LVEF"]
            ),
            rng=rng,
        )
    )

    _validate_missingness(
        original,
        observed,
    )

    report = build_missingness_report(
        original,
        observed,
    )

    ML_DATA.mkdir(
        parents=True,
        exist_ok=True,
    )

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        ML_DATA
        / "observed_dataset.csv"
    )

    report_path = (
        DATA_QUALITY_REPORTS
        / "missingness_report.csv"
    )

    observed.to_csv(
        output_path,
        index=False,
    )

    report.to_csv(
        report_path,
        index=False,
    )

    print(
        f"Rows: {len(observed):,}"
    )

    print(
        "Patients: "
        f"{observed['USUBJID'].nunique():,}"
    )

    print(
        f"Saved: {output_path}"
    )

    print(
        f"Saved: {report_path}"
    )

    return observed


if __name__ == "__main__":
    inject_missingness()

