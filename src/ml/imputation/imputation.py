from __future__ import annotations

import json

import pandas as pd

from src.utils.config import (
    DATA_QUALITY_REPORTS,
    ML_DATA,
)

from src.utils.constants import (
    BASELINE_CATEGORICAL_COLUMNS,
    LONGITUDINAL_LABS,
)


SPLIT_FILES = {
    "TRAIN": "train_observed.csv",
    "CALIBRATION": "calibration_observed.csv",
    "TEST": "test_observed.csv",
}


# ============================================================
# IO
# ============================================================

def load_split(
    filename: str,
) -> pd.DataFrame:

    path = ML_DATA / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Split dataset not found: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# ORDERING
# ============================================================

def sort_longitudinal(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "USUBJID",
        "CYCLE",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing)}"
        )

    return (
        df
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
        .copy()
    )


# ============================================================
# MISSINGNESS FLAGS
# ============================================================

def add_missingness_flags(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    result = df.copy()

    for column in columns:

        if column not in result.columns:
            raise ValueError(
                f"Imputation column missing: "
                f"{column}"
            )

        result[
            f"{column}_WAS_MISSING"
        ] = (
            result[column]
            .isna()
            .astype("int8")
        )

    return result


# ============================================================
# TRAIN-ONLY FALLBACK VALUES
# ============================================================

def fit_fallback_values(
    train_df: pd.DataFrame,
) -> dict[str, float | int]:

    values: dict[
        str,
        float | int,
    ] = {}

    # --------------------------------------------------------
    # Continuous longitudinal variables
    # --------------------------------------------------------

    for column in LONGITUDINAL_LABS:

        median = (
            train_df[column]
            .median()
        )

        if pd.isna(median):
            raise ValueError(
                "Cannot calculate TRAIN median "
                f"for {column}."
            )

        values[column] = float(
            median
        )

    # --------------------------------------------------------
    # Baseline categorical/ordinal variables
    # --------------------------------------------------------

    for column in (
        BASELINE_CATEGORICAL_COLUMNS
    ):

        mode = (
            train_df[column]
            .dropna()
            .mode()
        )

        if mode.empty:
            raise ValueError(
                "Cannot calculate TRAIN mode "
                f"for {column}."
            )

        value = mode.iloc[0]

        if hasattr(value, "item"):
            value = value.item()

        values[column] = value

    return values


# ============================================================
# LONGITUDINAL FORWARD FILL
# ============================================================

def forward_fill_history(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    result[LONGITUDINAL_LABS] = (
        result
        .groupby(
            "USUBJID",
            sort=False,
        )[LONGITUDINAL_LABS]
        .ffill()
    )

    return result


# ============================================================
# APPLY TRAIN FALLBACK
# ============================================================

def apply_fallback_values(
    df: pd.DataFrame,
    fallback_values: dict[
        str,
        float | int,
    ],
) -> pd.DataFrame:

    result = df.copy()

    for column, value in (
        fallback_values.items()
    ):

        if column not in result.columns:
            raise ValueError(
                f"Fallback column missing: "
                f"{column}"
            )

        result[column] = (
            result[column]
            .fillna(value)
        )

    return result


# ============================================================
# ONE SPLIT
# ============================================================

def impute_split(
    df: pd.DataFrame,
    fallback_values: dict[
        str,
        float | int,
    ],
) -> pd.DataFrame:

    result = sort_longitudinal(df)

    imputation_columns = (
        LONGITUDINAL_LABS
        + BASELINE_CATEGORICAL_COLUMNS
    )

    # Record missingness BEFORE filling anything.
    result = add_missingness_flags(
        result,
        imputation_columns,
    )

    # Only longitudinal clinical measurements are
    # carried forward within a patient.
    result = forward_fill_history(
        result
    )

    # Remaining missing values use parameters estimated
    # from TRAIN only.
    result = apply_fallback_values(
        result,
        fallback_values,
    )

    return result


# ============================================================
# VALIDATION
# ============================================================

def _validate_imputation(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dataset_name: str,
) -> None:

    if len(before) != len(after):
        raise ValueError(
            f"{dataset_name}: row count changed "
            "during imputation."
        )

    before_keys = (
        before[
            ["USUBJID", "CYCLE"]
        ]
        .reset_index(drop=True)
    )

    after_keys = (
        after[
            ["USUBJID", "CYCLE"]
        ]
        .reset_index(drop=True)
    )

    if not before_keys.equals(
        after_keys
    ):
        raise ValueError(
            f"{dataset_name}: patient-cycle "
            "identity changed during imputation."
        )

    required = (
        LONGITUDINAL_LABS
        + BASELINE_CATEGORICAL_COLUMNS
    )

    remaining = (
        after[required]
        .isna()
        .sum()
    )

    remaining = remaining[
        remaining > 0
    ]

    if not remaining.empty:
        raise ValueError(
            f"{dataset_name}: imputation "
            "incomplete:\n"
            f"{remaining}"
        )

    for column in required:

        flag = (
            f"{column}_WAS_MISSING"
        )

        if flag not in after.columns:
            raise ValueError(
                f"{dataset_name}: missing "
                f"indicator {flag}."
            )

        if not set(
            after[flag].unique()
        ).issubset({0, 1}):
            raise ValueError(
                f"{dataset_name}: invalid "
                f"missingness flag {flag}."
            )


# ============================================================
# IMPUTATION AUDIT
# ============================================================

def build_imputation_audit(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    rows = []

    columns = (
        LONGITUDINAL_LABS
        + BASELINE_CATEGORICAL_COLUMNS
    )

    for column in columns:

        rows.append(
            {
                "SPLIT": dataset_name,
                "VARIABLE": column,
                "N_MISSING_BEFORE": int(
                    before[column]
                    .isna()
                    .sum()
                ),
                "PCT_MISSING_BEFORE": float(
                    before[column]
                    .isna()
                    .mean()
                ),
                "N_MISSING_AFTER": int(
                    after[column]
                    .isna()
                    .sum()
                ),
                "PCT_MISSING_AFTER": float(
                    after[column]
                    .isna()
                    .mean()
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PIPELINE
# ============================================================

def run_imputation() -> None:

    print(
        "\n=== Longitudinal imputation ==="
    )

    splits = {
        name: load_split(filename)
        for name, filename
        in SPLIT_FILES.items()
    }

    # --------------------------------------------------------
    # Learn population fallback values from TRAIN ONLY.
    # --------------------------------------------------------

    train = sort_longitudinal(
        splits["TRAIN"]
    )

    fallback_values = (
        fit_fallback_values(
            train
        )
    )

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        DATA_QUALITY_REPORTS
        / "imputation_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            fallback_values,
            file,
            indent=2,
        )

    outputs = {}
    audit_tables = []

    for name, df in splits.items():

        before = sort_longitudinal(
            df
        )

        after = impute_split(
            before,
            fallback_values,
        )

        _validate_imputation(
            before,
            after,
            dataset_name=name,
        )

        outputs[name] = after

        audit_tables.append(
            build_imputation_audit(
                before,
                after,
                dataset_name=name,
            )
        )

    output_files = {
        "TRAIN": "train_imputed.csv",
        "CALIBRATION": (
            "calibration_imputed.csv"
        ),
        "TEST": "test_imputed.csv",
    }

    for name, df in outputs.items():

        path = (
            ML_DATA
            / output_files[name]
        )

        df.to_csv(
            path,
            index=False,
        )

        print(
            f"{name:12s} "
            f"rows={len(df):,} | "
            f"patients="
            f"{df['USUBJID'].nunique():,}"
        )

    audit = pd.concat(
        audit_tables,
        ignore_index=True,
    )

    audit.to_csv(
        DATA_QUALITY_REPORTS
        / "imputation_audit.csv",
        index=False,
    )

    print(
        "✓ TRAIN-only fallback "
        "parameters saved"
    )

    print(
        "✓ Imputation audit saved"
    )


if __name__ == "__main__":
    run_imputation()
