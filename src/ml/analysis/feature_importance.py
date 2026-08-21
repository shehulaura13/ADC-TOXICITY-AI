from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from src.ml.analysis._common import (
    TARGETS,
    get_analysis_dir,
    load_final_artifacts,
)


def run_feature_importance(
    target: str,
):

    print()
    print("=" * 80)
    print(
        f"FEATURE IMPORTANCE | {target}"
    )
    print("=" * 80)

    model, _, feature_names = (
        load_final_artifacts(
            target
        )
    )

    booster = (
        model.get_booster()
    )

    # --------------------------------------------------------
    # Gain is generally more informative than raw split count
    # for this global tree-model diagnostic.
    # --------------------------------------------------------

    gain = booster.get_score(
        importance_type="gain"
    )

    rows = []

    for index, feature in enumerate(
        feature_names
    ):

        xgb_feature_name = (
            f"f{index}"
        )

        rows.append({
            "Feature": feature,
            "Gain": float(
                gain.get(
                    xgb_feature_name,
                    0.0,
                )
            ),
        })

    report = (
        pd.DataFrame(rows)
        .sort_values(
            "Gain",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    total_gain = (
        report["Gain"].sum()
    )

    if total_gain > 0:

        report["Gain_Percent"] = (
            report["Gain"]
            / total_gain
            * 100
        )

    else:

        report["Gain_Percent"] = 0.0

    report.insert(
        0,
        "Rank",
        range(
            1,
            len(report) + 1,
        ),
    )

    output_dir = get_analysis_dir(
        "feature_importance",
        target,
    )

    report.to_csv(
        output_dir
        / "xgboost_gain_importance.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    top = (
        report.head(20)
        .sort_values(
            "Gain",
            ascending=True,
        )
    )

    plt.figure(
        figsize=(9, 7)
    )

    plt.barh(
        top["Feature"],
        top["Gain"],
    )

    plt.xlabel(
        "XGBoost Gain"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        f"Top feature importance | {target}"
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
        report.head(20)
        .to_string(index=False)
    )

    print(
        f"\nSaved -> {output_dir}"
    )

    return report


def main():

    for target in TARGETS:

        run_feature_importance(
            target
        )


if __name__ == "__main__":
    main()

