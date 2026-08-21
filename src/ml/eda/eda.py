import pandas as pd

from src.utils.config import ML_DATA

from src.ml.eda.overview import (
    dataset_overview,
)

from src.ml.eda.missingness import (
    missingness_report,
)

from src.ml.eda.statistics import (
    descriptive_statistics,
)

from src.ml.eda.targets import (
    target_balance,
)

from src.ml.eda.plots import (
    correlation_heatmap,
    plot_distributions,
    boxplots_by_target,
    target_prevalence_plot,
)

from src.ml.eda.validator import (
    validate_eda,
)

from src.ml.eda.outliers import (
    outlier_report,
)

from src.ml.eda.feature_target_statistics import (
    feature_target_statistics,
)

from src.ml.eda.eda_summary import (
    generate_eda_summary,
)


def main():

    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    # ========================================================
    # IMPORTANT:
    # EDA decisions are made on TRAIN ONLY.
    # ========================================================

    input_path = (
        ML_DATA
        / "train_features.csv"
    )

    print(
        "\nLoading TRAIN feature dataset..."
    )

    print(
        f"Input: {input_path}"
    )

    df = pd.read_csv(
        input_path
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {df.shape[1]:,}"
    )

    print(
        f"Patients: "
        f"{df['USUBJID'].nunique():,}"
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print(
        "\nRunning validation..."
    )

    validate_eda(df)

    # ========================================================
    # OVERVIEW
    # ========================================================

    print(
        "\nDataset overview..."
    )

    dataset_overview(df)

    # ========================================================
    # MISSINGNESS
    # ========================================================

    print(
        "\nMissingness..."
    )

    missingness_report(df)

    # ========================================================
    # DESCRIPTIVE STATISTICS
    # ========================================================

    print(
        "\nDescriptive statistics..."
    )

    descriptive_statistics(df)

    # ========================================================
    # TARGET BALANCE
    # ========================================================

    print(
        "\nTarget balance..."
    )

    target_balance(df)

    # ========================================================
    # TARGET PREVALENCE PLOT
    # ========================================================

    print(
        "\nTarget prevalence plot..."
    )

    target_prevalence_plot(df)

    # ========================================================
    # CORRELATION
    # ========================================================

    print(
        "\nClinical / exposure correlations..."
    )

    correlation_heatmap(df)

    # ========================================================
    # DISTRIBUTIONS
    # ========================================================

    print(
        "\nFeature distributions..."
    )

    plot_distributions(df)

    # ========================================================
    # TARGET BOXPLOTS
    # ========================================================

    print(
        "\nFeature vs NEXT_ANY_G3 boxplots..."
    )

    boxplots_by_target(df)

    # ========================================================
    # OUTLIERS
    # ========================================================

    print(
        "\nOutlier report..."
    )

    outlier_report(df)

    # ========================================================
    # FEATURE / TARGET ASSOCIATIONS
    # ========================================================

    print(
        "\nFeature vs target statistics..."
    )

    feature_target_statistics(df)

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\nGenerating EDA summary..."
    )

    generate_eda_summary(df)

    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n" + "=" * 70)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        "\nImportant:"
    )

    print(
        "EDA decisions were based on TRAIN only."
    )

    print(
        "No columns were physically dropped."
    )

    print(
        "Next step: feature-quality / feature-selection review."
    )


if __name__ == "__main__":
    main()


