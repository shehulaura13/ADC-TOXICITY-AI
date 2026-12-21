from __future__ import annotations

import pandas as pd

from src.utils.config import (
    DATA_QUALITY_REPORTS,
    ML_DATA,
)


INPUT_FILE = "train_observed.csv"


def load_train_observed() -> pd.DataFrame:

    path = ML_DATA / INPUT_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"TRAIN observed dataset not found: {path}"
        )

    return pd.read_csv(path)


def build_missingness_report(
    df: pd.DataFrame,
) -> pd.DataFrame:

    report = pd.DataFrame(
        {
            "VARIABLE": df.columns,
            "N_MISSING": [
                int(df[col].isna().sum())
                for col in df.columns
            ],
            "PCT_MISSING": [
                float(df[col].isna().mean())
                for col in df.columns
            ],
        }
    )

    return (
        report
        .sort_values(
            "PCT_MISSING",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def build_numeric_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:

    numeric = df.select_dtypes(
        include="number"
    )

    if numeric.empty:
        return pd.DataFrame()

    summary = (
        numeric
        .describe()
        .T
        .reset_index()
        .rename(
            columns={
                "index": "VARIABLE",
            }
        )
    )

    return summary


def build_cycle_distribution(
    df: pd.DataFrame,
) -> pd.DataFrame:

    return (
        df.groupby("CYCLE")
        .agg(
            N_ROWS=("USUBJID", "size"),
            N_PATIENTS=(
                "USUBJID",
                "nunique",
            ),
        )
        .reset_index()
    )

def build_cycle_continuity_report(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = {"USUBJID", "CYCLE"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    if df["USUBJID"].isna().any():
        raise ValueError("Missing patient identifiers.")

    if df["CYCLE"].isna().any():
        raise ValueError("Missing cycle numbers.")

    if df.duplicated(["USUBJID", "CYCLE"]).any():
        raise ValueError("Duplicate patient-cycle records.")

    ordered = df.sort_values(["USUBJID", "CYCLE"]).copy()

    ordered["PREVIOUS_CYCLE"] = (
        ordered.groupby("USUBJID")["CYCLE"].shift(1)
    )

    ordered["CYCLE_GAP"] = (
        ordered["CYCLE"] - ordered["PREVIOUS_CYCLE"]
    )

    report = (
        ordered.groupby("USUBJID")
        .agg(
            N_CYCLES=("CYCLE", "size"),
            FIRST_CYCLE=("CYCLE", "min"),
            LAST_CYCLE=("CYCLE", "max"),
            N_GAPS=(
                "CYCLE_GAP",
                lambda x: int((x.dropna() != 1).sum()),
            ),
        )
        .reset_index()
    )

    return report




def run_data_quality_eda() -> None:

    print(
        "\n=== TRAIN pre-imputation data QC ==="
    )

    df = load_train_observed()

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

    if df.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():
        raise ValueError(
            "Duplicate TRAIN patient-cycle rows."
        )

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    missingness = (
        build_missingness_report(df)
    )

    numeric = (
        build_numeric_summary(df)
    )

    cycles = (
        build_cycle_distribution(df)
    )

    continuity = build_cycle_continuity_report(df)

    continuity.to_csv( DATA_QUALITY_REPORTS
            / "train_cycle_continuity.csv",
            index=False,)

    missingness.to_csv(
        DATA_QUALITY_REPORTS
        / "train_missingness_pre_imputation.csv",
        index=False,
    )

    numeric.to_csv(
        DATA_QUALITY_REPORTS
        / "train_numeric_summary_pre_imputation.csv",
        index=False,
    )

    cycles.to_csv(
        DATA_QUALITY_REPORTS
        / "train_cycle_distribution.csv",
        index=False,
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Patients: {df['USUBJID'].nunique():,}"
    )

    print(
        "✓ TRAIN pre-imputation QC saved"
    )


if __name__ == "__main__":
    run_data_quality_eda()
