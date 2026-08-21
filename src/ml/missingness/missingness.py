import numpy as np
import pandas as pd

from src.utils.config import ML_DATA
from src.ml.missingness.missingness_validator import (
    validate_missingness,
)
from src.utils.constants import MISSINGNESS_CONFIG


# ============================================================
# LOAD
# ============================================================

def load_ml_master() -> pd.DataFrame:

    path = ML_DATA / "ml_master.csv"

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

    df = df.copy()

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in ML_MASTER."
        )

    if not 0 <= missing_rate <= 1:
        raise ValueError(
            f"Invalid missing rate for {column}: "
            f"{missing_rate}"
        )

    # Only choose currently observed values.
    eligible = df.index[df[column].notna()]

    n_missing = int(
        len(eligible) * missing_rate
    )

    if n_missing == 0:
        return df

    idx = rng.choice(
        eligible,
        size=n_missing,
        replace=False,
    )

    df.loc[idx, column] = np.nan

    return df


# ============================================================
# PATIENT-LEVEL MISSINGNESS
# ============================================================

def inject_patient_level_missingness(
    df: pd.DataFrame,
    column: str,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:

    df = df.copy()

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in ML_MASTER."
        )

    patients = (
        df.loc[df[column].notna(), "USUBJID"]
        .drop_duplicates()
        .to_numpy()
    )

    n_missing = int(
        len(patients) * missing_rate
    )

    if n_missing == 0:
        return df

    selected_patients = rng.choice(
        patients,
        size=n_missing,
        replace=False,
    )

    mask = df["USUBJID"].isin(
        selected_patients
    )

    df.loc[mask, column] = np.nan

    return df


# ============================================================
# MAR
# ============================================================

def inject_mar(
    df: pd.DataFrame,
    column: str,
    condition: pd.Series,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:

    df = df.copy()

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in ML_MASTER."
        )

    eligible = df.index[
        condition & df[column].notna()
    ]

    n_missing = int(
        len(eligible) * missing_rate
    )

    if n_missing == 0:
        return df

    idx = rng.choice(
        eligible,
        size=n_missing,
        replace=False,
    )

    df.loc[idx, column] = np.nan

    return df


# ============================================================
# REPORT
# ============================================================

def generate_missingness_report(
    df: pd.DataFrame,
) -> pd.DataFrame:

    report = pd.DataFrame(
        {
            "Variable": df.columns,
            "Missing": df.isna().sum().values,
            "Percent": (
                df.isna().mean() * 100
            ).round(2).values,
        }
    )

    return report.sort_values(
        "Percent",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

def save_outputs(
    observed: pd.DataFrame,
    report: pd.DataFrame,
) -> None:

    observed.to_csv(
        ML_DATA / "observed_dataset.csv",
        index=False,
    )

    report.to_csv(
        ML_DATA / "missingness_report.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def inject_missingness():

    print("=" * 60)
    print("INJECTING MISSINGNESS")
    print("=" * 60)

    original = load_ml_master()

    observed = original.copy()

    rng = np.random.default_rng(42)

    # --------------------------------------------------------
    # Basic structure checks
    # --------------------------------------------------------

    original_rows = len(original)

    original_patients = (
        original["USUBJID"].nunique()
    )

    # --------------------------------------------------------
    # MCAR
    # --------------------------------------------------------

    for column, rate in MISSINGNESS_CONFIG.items():

        if column == "ECOG":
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
    # Patient-level missingness because ECOG is a
    # patient-level / baseline-style clinical variable.
    # --------------------------------------------------------

    if "ECOG" in MISSINGNESS_CONFIG:

        observed = inject_patient_level_missingness(
            observed,
            column="ECOG",
            missing_rate=MISSINGNESS_CONFIG["ECOG"],
            rng=rng,
        )

    # --------------------------------------------------------
    # LVEF MAR
    #
    # LVEF is allowed to be missing after Cycle 1.
    # Cycle 1 remains observed.
    # --------------------------------------------------------

    observed = inject_mar(
        observed,
        column="LVEF",
        condition=observed["CYCLE"] != 1,
        missing_rate=0.25,
        rng=rng,
    )

    # --------------------------------------------------------
    # Structural validation
    # --------------------------------------------------------

    if len(observed) != original_rows:
        raise ValueError(
            "Missingness injection changed row count."
        )

    if (
        observed["USUBJID"].nunique()
        != original_patients
    ):
        raise ValueError(
            "Missingness injection changed patient count."
        )

    if not observed["USUBJID"].equals(
        original["USUBJID"]
    ):
        raise ValueError(
            "USUBJID changed during missingness injection."
        )

    if not observed["CYCLE"].equals(
        original["CYCLE"]
    ):
        raise ValueError(
            "CYCLE changed during missingness injection."
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = generate_missingness_report(
        observed
    )

    validate_missingness(
        original=original,
        observed=observed,
        report=report,
        config=MISSINGNESS_CONFIG,
    )

    save_outputs(
        observed,
        report,
    )

    print()
    print(
        f"Original rows : {len(original):,}"
    )

    print(
        f"Observed rows : {len(observed):,}"
    )

    print(
        f"Patients      : "
        f"{observed['USUBJID'].nunique():,}"
    )

    print()
    print("Missingness report:")
    print(report)

    print()
    print(
        "Observed dataset saved successfully."
    )


if __name__ == "__main__":
    inject_missingness()




