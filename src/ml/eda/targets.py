import pandas as pd

from src.utils.config import EDA_TABLES

from src.ml.eda.eda_scope import (
    TARGET_COLUMNS,
)


def target_balance(
    df: pd.DataFrame,
):

    rows = []

    print("\nTarget Balance")
    print("=" * 60)

    for target in TARGET_COLUMNS:

        positives = int(
            df[target].sum()
        )

        total = len(df)

        negatives = total - positives

        percent = (
            positives
            / total
            * 100
        )

        rows.append({

            "Target": target,

            "Positive": positives,

            "Negative": negatives,

            "Total": total,

            "PositivePercent":
                round(percent, 3),

        })

        print(
            f"{target:<18}"
            f"Positive={positives:>5} "
            f"({percent:>6.3f}%) "
            f"Negative={negatives:>6}"
        )

    report = pd.DataFrame(rows)

    report.to_csv(
        EDA_TABLES
        / "target_balance.csv",
        index=False,
    )

    return report


