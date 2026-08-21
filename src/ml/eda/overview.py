import pandas as pd

from src.utils.config import EDA_TABLES


def dataset_overview(
    df: pd.DataFrame,
):

    patient_sizes = (
        df.groupby("USUBJID")
        .size()
    )

    summary = {

        "Rows": len(df),

        "Columns": len(df.columns),

        "Patients": df["USUBJID"].nunique(),

        "Max_Cycle": df["CYCLE"].max(),

        "Min_Cycle": df["CYCLE"].min(),

        "Mean_Cycles_Per_Patient":
            round(
                patient_sizes.mean(),
                2,
            ),

        "Median_Cycles_Per_Patient":
            round(
                patient_sizes.median(),
                2,
            ),

        "Max_Cycles_Per_Patient":
            int(
                patient_sizes.max()
            ),

    }

    summary_df = pd.DataFrame(
        summary,
        index=[0],
    )

    print("\nDataset Overview")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    summary_df.to_csv(
        EDA_TABLES / "dataset_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Patient-level cycle distribution
    # --------------------------------------------------------

    patient_cycle_report = (
        patient_sizes
        .describe()
        .to_frame(
            "Cycles_Per_Patient"
        )
    )

    patient_cycle_report.to_csv(
        EDA_TABLES
        / "patient_cycle_distribution.csv"
    )

    return summary_df


