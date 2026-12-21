from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.config import (
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.training.frozen_preparation import (
    load_base_package,
)


TOP_K = 20


def clean_feature_name(
    name: str,
) -> str:

    if "__" in name:
        return name.split("__", 1)[1]

    return name


def run_target(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"FEATURE IMPORTANCE | {target}"
    )
    print("=" * 80)

    package = load_base_package(
        target
    )

    model = package["model"]

    feature_names = [
        clean_feature_name(name)
        for name in package[
            "processed_features"
        ]
    ]

    booster = model.get_booster()

    raw_gain = (
        booster.get_score(
            importance_type="gain"
        )
    )

    rows = []

    for index, feature in enumerate(
        feature_names
    ):

        # XGBoost may identify transformed columns as f0, f1...
        key = f"f{index}"

        gain = float(
            raw_gain.get(
                key,
                0.0,
            )
        )

        rows.append({
            "FEATURE":
                feature,

            "GAIN":
                gain,
        })

    importance = pd.DataFrame(
        rows
    )

    total_gain = (
        importance["GAIN"]
        .sum()
    )

    if total_gain > 0:

        importance[
            "GAIN_PROPORTION"
        ] = (
            importance["GAIN"]
            / total_gain
        )

    else:

        importance[
            "GAIN_PROPORTION"
        ] = 0.0

    importance = (
        importance
        .sort_values(
            "GAIN",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance.insert(
        0,
        "RANK",
        np.arange(
            1,
            len(importance) + 1,
        ),
    )

    output_dir = (
        REPORTS_DIR
        / "analysis"
        / "feature_importance"
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    importance.to_csv(
        output_dir
        / "xgboost_gain_importance.csv",
        index=False,
    )

    top = (
        importance
        .head(TOP_K)
        .sort_values(
            "GAIN_PROPORTION"
        )
    )

    plt.figure(
        figsize=(9, 7)
    )

    plt.barh(
        top["FEATURE"],
        top["GAIN_PROPORTION"],
    )

    plt.xlabel(
        "Proportion of XGBoost gain"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        f"{target} — XGBoost gain importance"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "xgboost_gain_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        importance.head(
            TOP_K
        ).to_string(
            index=False
        )
    )


def main():

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):
        run_target(target)


if __name__ == "__main__":
    main()
