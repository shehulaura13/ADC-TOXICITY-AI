from pathlib import Path

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from src.utils.config import (
    ML_DATA,
)

TARGET_COLUMNS = [

    "NEXT_ANY_G3",

    "NEXT_ANC_G3",

    "NEXT_PLT_G3",

    "NEXT_LIVER_G3",

]


def create_data_splits():

    print("Loading feature dataset...")

    df = pd.read_csv(

        ML_DATA /

        "observed_with_targets.csv"

    )

    groups = df["USUBJID"]

    # -------------------------
    # First split
    # -------------------------

    splitter = GroupShuffleSplit(

        n_splits=1,

        test_size=0.30,

        random_state=42,

    )

    train_idx, temp_idx = next(

        splitter.split(

            df,

            groups=groups,

        )

    )

    train_df = df.iloc[train_idx]

    temp_df = df.iloc[temp_idx]

    # -------------------------
    # Second split
    # -------------------------

    splitter2 = GroupShuffleSplit(

        n_splits=1,

        test_size=0.50,

        random_state=42,

    )

    cal_idx, test_idx = next(

        splitter2.split(

            temp_df,

            groups=temp_df["USUBJID"],

        )

    )

    calibration_df = temp_df.iloc[cal_idx]

    test_df = temp_df.iloc[test_idx]

    print()

    print("Patients")

    print(

        "Train:",

        train_df["USUBJID"].nunique()

    )

    print(

        "Calibration:",

        calibration_df["USUBJID"].nunique()

    )

    print(

        "Test:",

        test_df["USUBJID"].nunique()

    )


    train_patients = set(
    train_df["USUBJID"]
)

    cal_patients = set(
        calibration_df["USUBJID"]
    )

    test_patients = set(
        test_df["USUBJID"]
    )

    if train_patients & cal_patients:
        raise ValueError(
            "Patient leakage between train and calibration."
        )

    if train_patients & test_patients:
        raise ValueError(
            "Patient leakage between train and test."
        )

    if cal_patients & test_patients:
        raise ValueError(
            "Patient leakage between calibration and test."
        )



    train_df.to_csv(

        ML_DATA /

        "train.csv",

        index=False,

    )

    calibration_df.to_csv(

        ML_DATA /

        "calibration.csv",

        index=False,

    )

    test_df.to_csv(

        ML_DATA /

        "test.csv",

        index=False,

    )



    print("\nRows")
    print("Train:", len(train_df))
    print("Calibration:", len(calibration_df))
    print("Test:", len(test_df))
  



    print("Patient split completed.")


if __name__ == "__main__":
    create_data_splits()