
import pandas as pd

from src.utils.config import ML_DATA

from src.ml.features.temporal import (
    build_temporal_features,
)

from src.ml.features.exposure import (
    build_exposure_features,
)

from src.ml.features.clinical_scores import (
    build_clinical_scores,
)

from src.ml.features.toxicity import (
    build_toxicity_features,
)

from src.ml.features.validator import (
    validate_features,
)


def _encode_binary_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    for col in df.columns:

        if df[col].dtype == "object":

            values = set(
                df[col]
                .dropna()
                .unique()
            )

            if values.issubset(
                {"Y", "N"}
            ):

                df[col] = (
                    df[col]
                    .replace({
                        "Y": 1,
                        "N": 0,
                    })
                    .astype(int)
                )

    return df


def build_features_for_dataset(
    input_path,
    output_path,
    dataset_name: str,
) -> pd.DataFrame:

    print("=" * 60)

    print(
        f"Building features for {dataset_name}..."
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = pd.read_csv(input_path)

    print(
        f"Loaded {len(df):,} rows"
    )

    # --------------------------------------------------------
    # Basic ordering
    # --------------------------------------------------------

    df = (
        df.sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Binary encoding
    # --------------------------------------------------------

    df = _encode_binary_columns(df)

    # --------------------------------------------------------
    # General features
    # --------------------------------------------------------
    df["HAS_PREVIOUS_CYCLE"] = (df["CYCLE"] > 0).astype(int)
    df["FIRST_CYCLE"] = (
        df["CYCLE"] == 1
    ).astype(int)

    df["LATE_TREATMENT"] = (
        df["CYCLE"] >= 6
    ).astype(int)



    # --------------------------------------------------------
    # Temporal features
    # --------------------------------------------------------

    print(
        "Building temporal features..."
    )

    df = build_temporal_features(df)

    # --------------------------------------------------------
    # Exposure features
    # --------------------------------------------------------

    print(
        "Building exposure features..."
    )

    df = build_exposure_features(df)

    # --------------------------------------------------------
    # Clinical features
    # --------------------------------------------------------

    print(
        "Building clinical scores..."
    )

    df = build_clinical_scores(df)

    # --------------------------------------------------------
    # Toxicity history features
    # --------------------------------------------------------

    print(
        "Building toxicity features..."
    )

    df = build_toxicity_features(df)

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_features(
        df,
        dataset_name=dataset_name,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Saved -> {output_path}"
    )

    print(
        f"Final shape: {df.shape}"
    )

    return df


def build_features():

    print("=" * 60)
    print(
        "FEATURE ENGINEERING PIPELINE"
    )
    print("=" * 60)

    train_path = (
        ML_DATA / "train_imputed.csv"
    )

    calibration_path = (
        ML_DATA / "calibration_imputed.csv"
    )

    test_path = (
        ML_DATA / "test_imputed.csv"
    )

    # ========================================================
    # TRAIN
    # ========================================================

    train_df = build_features_for_dataset(
        input_path=train_path,
        output_path=(
            ML_DATA / "train_features.csv"
        ),
        dataset_name="TRAIN",
    )

    # ========================================================
    # CALIBRATION
    # ========================================================

    calibration_df = build_features_for_dataset(
        input_path=calibration_path,
        output_path=(
            ML_DATA / "calibration_features.csv"
        ),
        dataset_name="CALIBRATION",
    )

    # ========================================================
    # TEST
    # ========================================================

    test_df = build_features_for_dataset(
        input_path=test_path,
        output_path=(
            ML_DATA / "test_features.csv"
        ),
        dataset_name="TEST",
    )

    print("=" * 60)
    print(
        "FEATURE ENGINEERING COMPLETE"
    )
    print("=" * 60)

    print(
        f"Train:       {train_df.shape}"
    )

    print(
        f"Calibration: {calibration_df.shape}"
    )

    print(
        f"Test:        {test_df.shape}"
    )

    return (
        train_df,
        calibration_df,
        test_df,
    )


if __name__ == "__main__":
    build_features()

