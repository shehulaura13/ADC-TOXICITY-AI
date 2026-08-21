from pathlib import Path

import pandas as pd

from sklearn.feature_selection import mutual_info_classif

from src.utils.config import (
    FEATURE_VALIDATION_REPORTS,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
    ID_COLUMNS,
)


def find_constant_features(
    X: pd.DataFrame,
    report_dir: Path,
) -> pd.DataFrame:

    constants = []

    for col in X.columns:

        if X[col].nunique(dropna=False) == 1:

            constants.append(col)

    report = pd.DataFrame(
        {"Feature": constants}
    )

    report.to_csv(
        report_dir / "constant_features.csv",
        index=False,
    )

    return report


def find_near_zero_variance(
    X: pd.DataFrame,
    report_dir: Path,
    threshold: float = 0.99,
) -> pd.DataFrame:

    rows = []

    for col in X.columns:

        counts = X[col].value_counts(
        normalize=True,
        dropna=False,
    )

        if counts.empty:
           continue

        most_common = counts.iloc[0]

        if most_common >= threshold:

            rows.append(
            {
                "Feature": col,
                "Most Common %": most_common,
            }
        )


    report = pd.DataFrame(rows)

    report.to_csv(
        report_dir / "near_zero_variance.csv",
        index=False,
    )

    return report


def check_missing_values(
    X: pd.DataFrame,
    report_dir: Path,
) -> pd.DataFrame:

    report = (
        X
        .isna()
        .sum()
        .reset_index()
    )

    report.columns = [

        "Feature",

        "Missing",

    ]

    report = report[
        report["Missing"] > 0
    ]

    report.to_csv(
        report_dir / "missing_values.csv",
        index=False,
    )

    return report

def check_class_balance(
    y: pd.Series,
    report_dir: Path,
) -> pd.DataFrame:

    report = (
        y
        .value_counts(dropna=False)
        .rename_axis("Class")
        .reset_index(name="Count")
    )

    report["Percent"] = (
        report["Count"] /
        report["Count"].sum()
    ) * 100

    if len(report) < 2:

       raise ValueError(

        "Target contains only one class."

    )


    report.to_csv(
        report_dir / "class_balance.csv",
        index=False,
    )

    return report




def check_data_leakage(
    X: pd.DataFrame,
):

    leakage = [

        col

        for col in (

            PREDICTION_TARGET_COLUMNS +
            ID_COLUMNS

        )

        if col in X.columns

    ]

    if leakage:

        raise ValueError(
            f"Leakage columns detected: {leakage}"
        )

    print("No leakage columns detected.")


def compute_mutual_information(
    X: pd.DataFrame,
    y: pd.Series,
    report_dir: Path,
) -> pd.DataFrame:
    
    X_numeric = X.select_dtypes(include="number").copy()
    X_numeric = X_numeric.dropna(axis=1,how="all")
    X_temp = X_numeric.fillna(X_numeric.median())

    # X_temp = X_temp.drop(columns=['TIME_SINCE_CARDIAC_G3', 'TIME_SINCE_OTHER_G3'])


    mi = mutual_info_classif(
        X_temp,
        y,
        random_state=42,
    )

    report = pd.DataFrame({

        "Feature": X_temp.columns,

        "Mutual Information": mi,

    })

    report = report.sort_values(

        "Mutual Information",

        ascending=False,

    )

    report.to_csv(
        report_dir / "mutual_information.csv",
        index=False,
    )

    return report


def generate_validation_summary(

    constant,

    nzv,

    missing,
    
    class_balance,

    report_dir: Path,

):

    summary = [

        "=" * 60,

        "FEATURE VALIDATION SUMMARY",

        "=" * 60,

        "",

        f"Constant Features: {len(constant)}",

        f"Near-Zero Variance Features: {len(nzv)}",

        f"Features With Missing Values: {len(missing)}",

        ]
    
    summary.extend([

    "",

    "Class Balance",

])

    for _, row in class_balance.iterrows():

        summary.append(

        f"Class {row['Class']}: "

        f"{row['Count']} "

        f"({row['Percent']:.2f}%)"

    )
        
    summary.extend([

    "",

    "STATUS",

    "READY FOR PREPROCESSING",

])




    with open(
        report_dir / "validation_summary.txt",
        "w",
    ) as f:

        f.write("\n".join(summary))






def validate_features(
    X: pd.DataFrame,
    y: pd.Series,
    report_dir: Path,
    target: str,
):

    constant = find_constant_features(
        X,
        report_dir,
    )

    nzv = find_near_zero_variance(
        X,
        report_dir,
    )

    missing = check_missing_values(
        X,
        report_dir,
    )

    class_balance = check_class_balance(

    y,

    report_dir,

)




    check_data_leakage(X)

    compute_mutual_information(
        X,
        y,
        report_dir,
    )

    generate_validation_summary(
        constant,
        nzv,
        missing,
        class_balance,
        report_dir,
    )


    print(
        f"Feature validation completed for {target}."
    )

   

