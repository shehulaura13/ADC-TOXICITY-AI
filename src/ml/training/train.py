import pandas as pd

from src.utils.config import ML_DATA

from src.utils.constants import (
    TRAINABLE_TARGETS,
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.trainer import (
    run_training_development,
)


def load_train_dataset():

    return pd.read_csv(
        ML_DATA / "train_final.csv"
    )


def main():

    train_df = load_train_dataset()

    print("=" * 80)
    print(
        "ADC TOXICITY MODEL DEVELOPMENT"
    )
    print("=" * 80)

    print(
        f"Raw TRAIN rows: "
        f"{len(train_df):,}"
    )

    print(
        f"TRAIN patients: "
        f"{train_df['USUBJID'].nunique():,}"
    )

    # --------------------------------------------------------
    # Remove terminal rows once, centrally.
    # --------------------------------------------------------

    train_model = get_modeling_population(
        train_df
    )

    print(
        f"Eligible TRAIN rows: "
        f"{len(train_model):,}"
    )

    print(
        f"Eligible TRAIN patients: "
        f"{train_model['USUBJID'].nunique():,}"
    )

    print()
    print("Targets:")

    for target in TRAINABLE_TARGETS:

        positives = int(
            train_model[target].sum()
        )

        print(
            f"  {target}: "
            f"{positives:,} positives "
            f"({train_model[target].mean():.3%})"
        )

    # --------------------------------------------------------
    # Development
    # --------------------------------------------------------

    for target in TRAINABLE_TARGETS:

        run_training_development(
            train_model,
            target,
        )

    print()
    print("=" * 80)
    print(
        "MODEL DEVELOPMENT COMPLETED"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()


