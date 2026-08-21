import pandas as pd

from src.utils.config import ML_DATA
from src.ml.imputation.imputation_validator import validate_imputation


# ============================================================
# Columns that receive longitudinal imputation
# ============================================================

LONGITUDINAL_COLUMNS = [
    "ALT",
    "AST",
    "ALB",
    "ALP",
    "BILI",
    "ANC",
    "PLAT",
    "LVEF",
]

ECOG_COLUMN = "ECOG"


# ============================================================
# Load split
# ============================================================

def load_split(filename: str) -> pd.DataFrame:

    path = ML_DATA / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# Sort longitudinal data
# ============================================================

def sort_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "USUBJID",
        "CYCLE",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset missing required columns: "
            f"{sorted(missing)}"
        )

    return (
        df
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )


# ============================================================
# Add missingness indicators
# ============================================================

def add_missingness_flags(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    df = df.copy()

    for col in columns:

        if col not in df.columns:
            raise ValueError(
                f"Missing imputation column: {col}"
            )

        df[f"{col}_WAS_MISSING"] = (
            df[col].isna().astype(int)
        )

    return df


# ============================================================
# Longitudinal forward fill
# ============================================================

def forward_fill(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    df = df.copy()

    df[columns] = (
        df
        .groupby("USUBJID")[columns]
        .ffill()
    )

    return df


# ============================================================
# Learn fallback values from TRAIN ONLY
# ============================================================

def fit_fallback_values(
    train_df: pd.DataFrame,
    columns: list[str],
) -> dict[str, float]:

    fallback_values = {}

    for col in columns:

        median = train_df[col].median()

        if pd.isna(median):
            raise ValueError(
                f"Cannot calculate training median "
                f"for {col}."
            )

        fallback_values[col] = float(median)

    # ECOG is ordinal, so use the training mode.
    if ECOG_COLUMN in train_df.columns:

        mode = train_df[ECOG_COLUMN].mode()

        if mode.empty:
            raise ValueError(
                "Cannot calculate training ECOG mode."
            )

        fallback_values[ECOG_COLUMN] = mode.iloc[0]
        

    return fallback_values


# ============================================================
# Apply TRAIN-derived fallback values
# ============================================================

def apply_fallback_values(
    df: pd.DataFrame,
    fallback_values: dict[str, float],
) -> pd.DataFrame:

    df = df.copy()

    for col, value in fallback_values.items():

        if col not in df.columns:
            continue

        df[col] = df[col].fillna(value)

    return df


# ============================================================
# Impute one split
# ============================================================

def impute_split(
    df: pd.DataFrame,
    fallback_values: dict[str, float],
) -> pd.DataFrame:

    df = sort_dataset(df)

    df = add_missingness_flags(
        df,
        LONGITUDINAL_COLUMNS + [ECOG_COLUMN],
    )

    # Carry the last available observation forward
    # within each patient.
    df = forward_fill(
        df,
        LONGITUDINAL_COLUMNS,
    )

    # Any remaining missing values are first-cycle
    # / never-observed values and receive TRAIN-derived
    # fallback statistics.
    df = apply_fallback_values(
        df,
        fallback_values,
    )

    return df


# ============================================================
# Main pipeline
# ============================================================

def run_imputation():

    print("=" * 60)
    print("LONGITUDINAL IMPUTATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load already-created patient-level splits
    # --------------------------------------------------------

    print("\nLoading splits...")

    train_df = load_split("train.csv")
    calibration_df = load_split("calibration.csv")
    test_df = load_split("test.csv")

    print(
        f"Train:       {len(train_df):,} rows | "
        f"{train_df['USUBJID'].nunique():,} patients"
    )

    print(
        f"Calibration: {len(calibration_df):,} rows | "
        f"{calibration_df['USUBJID'].nunique():,} patients"
    )

    print(
        f"Test:        {len(test_df):,} rows | "
        f"{test_df['USUBJID'].nunique():,} patients"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Fit fallback statistics using TRAIN ONLY.
    # --------------------------------------------------------

    print("\nFitting TRAIN-only fallback values...")

    train_for_fit = sort_dataset(train_df)

    fallback_values = fit_fallback_values(
        train_for_fit,
        LONGITUDINAL_COLUMNS,
    )

    print("\nTraining fallback values:")

    for col, value in fallback_values.items():

        if isinstance(value, (int, float)):
            print(f"{col}: {value:.4f}")
        else:
            print(f"{col}: {value}")


    # --------------------------------------------------------
    # Impute TRAIN
    # --------------------------------------------------------

    print("\nImputing TRAIN...")

    train_imputed = impute_split(
        train_df,
        fallback_values,
    )

    # --------------------------------------------------------
    # Impute CALIBRATION
    # --------------------------------------------------------

    print("Imputing CALIBRATION...")

    calibration_imputed = impute_split(
        calibration_df,
        fallback_values,
    )

    # --------------------------------------------------------
    # Impute TEST
    # --------------------------------------------------------

    print("Imputing TEST...")

    test_imputed = impute_split(
        test_df,
        fallback_values,
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    print("\nValidating TRAIN...")
    validate_imputation(train_imputed)

    print("Validating CALIBRATION...")
    validate_imputation(calibration_imputed)

    print("Validating TEST...")
    validate_imputation(test_imputed)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    train_path = ML_DATA / "train_imputed.csv"
    calibration_path = ML_DATA / "calibration_imputed.csv"
    test_path = ML_DATA / "test_imputed.csv"

    train_imputed.to_csv(
        train_path,
        index=False,
    )

    calibration_imputed.to_csv(
        calibration_path,
        index=False,
    )

    test_imputed.to_csv(
        test_path,
        index=False,
    )

    print("\nSaved:")

    print(train_path)
    print(calibration_path)
    print(test_path)

    print("\n" + "=" * 60)
    print("IMPUTATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_imputation()










