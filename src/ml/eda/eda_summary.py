from pathlib import Path

import pandas as pd

from src.utils.config import (
    EDA_REPORTS,
    EDA_TABLES,
)

from src.ml.eda.eda_scope import (
    TARGET_COLUMNS,
)


def generate_eda_summary(
    df: pd.DataFrame,
) -> None:

    report = []

    report.append("=" * 60)
    report.append("EDA SUMMARY")
    report.append("=" * 60)
    report.append("")

    # ========================================================
    # Dataset
    # ========================================================

    report.append("DATASET")
    report.append(
        f"Rows: {len(df):,}"
    )

    report.append(
        f"Columns: {df.shape[1]:,}"
    )

    report.append(
        f"Patients: "
        f"{df['USUBJID'].nunique():,}"
    )

    report.append(
        f"Maximum Cycle: "
        f"{df['CYCLE'].max()}"
    )

    report.append("")

    # ========================================================
    # Missingness
    # ========================================================

    report.append("MISSINGNESS")

    total_missing = int(
        df.isna().sum().sum()
    )

    report.append(
        f"Total Missing Cells: "
        f"{total_missing:,}"
    )

    report.append("")

    # ========================================================
    # Targets
    # ========================================================

    report.append(
        "NEXT-CYCLE TARGET BALANCE"
    )

    for target in TARGET_COLUMNS:

        if target not in df.columns:
            continue

        positives = int(
            df[target].sum()
        )

        negatives = (
            len(df) - positives
        )

        pct = (
            positives
            / len(df)
            * 100
        )

        report.append(
            f"{target}: "
            f"{positives:,} positive "
            f"({pct:.3f}%), "
            f"{negatives:,} negative"
        )

    report.append("")

    # ========================================================
    # Outliers
    # ========================================================

    outlier_file = (
        EDA_TABLES
        / "outlier_report.csv"
    )

    if Path(outlier_file).exists():

        outliers = pd.read_csv(
            outlier_file
        )

        report.append(
            "OUTLIER SUMMARY"
        )

        if not outliers.empty:

            for _, row in (
                outliers
                .sort_values(
                    "Outlier_Percent",
                    ascending=False,
                )
                .head(15)
                .iterrows()
            ):

                report.append(
                    f"{row['Feature']}: "
                    f"{int(row['Total_Outliers'])} "
                    f"outliers "
                    f"({row['Outlier_Percent']:.2f}%)"
                )

        else:

            report.append(
                "No numeric outlier "
                "results available."
            )

        report.append("")

    # ========================================================
    # Important methodological note
    # ========================================================

    report.append(
        "METHODOLOGICAL STATUS"
    )

    report.append(
        "EDA performed on TRAIN only."
    )

    report.append(
        "No feature selection performed during EDA."
    )

    report.append(
        "No test/calibration information used "
        "for feature decisions."
    )

    report.append(
        "Current-cycle toxicity excluded from "
        "primary V1 predictor scope."
    )

    report.append(
        "Cardiac/other endpoints excluded from "
        "the four-model V1 target scope."
    )

    report.append("")

    report.append(
        "NEXT STEP"
    )

    report.append(
        "Perform feature-quality and feature-selection "
        "review before model training."
    )

    report.append("")

    EDA_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        EDA_REPORTS
        / "eda_summary.txt"
    )

    with open(
        output,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "\n".join(report)
        )

    print(
        f"EDA summary generated -> {output}"
    )



