import pandas as pd

from src.utils.config import ML_DATA


DATASETS = {
    "TRAIN": ML_DATA / "train_final.csv",
    "CALIBRATION": ML_DATA / "calibration_final.csv",
    "TEST": ML_DATA / "test_final.csv",
}


def inspect_missingness(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    print()
    print("=" * 70)
    print(f"FINAL MISSINGNESS: {dataset_name}")
    print("=" * 70)

    missing = (
        df.isna()
        .sum()
        .sort_values(
            ascending=False
        )
    )

    missing = missing[
        missing > 0
    ]

    if missing.empty:

        print("No missing values.")
        return

    report = pd.DataFrame({
        "Feature": missing.index,
        "Missing": missing.values,
        "Percent": (
            missing.values
            / len(df)
            * 100
        ),
    })

    print(
        report.to_string(
            index=False
        )
    )

    print(
        f"\nTotal missing cells: "
        f"{int(df.isna().sum().sum()):,}"
    )


def main():

    print("=" * 70)
    print("FINAL DATASET MISSINGNESS AUDIT")
    print("=" * 70)

    for name, path in DATASETS.items():

        print(
            f"\nLoading {name}..."
        )

        df = pd.read_csv(path)

        print(
            f"Rows: {len(df):,}"
        )

        print(
            f"Columns: {len(df.columns)}"
        )

        inspect_missingness(
            df,
            name,
        )


if __name__ == "__main__":
    main()

