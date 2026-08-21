import pandas as pd


def validate_adeg(
    adeg: pd.DataFrame
) -> None:

    required = [

        "USUBJID",

        "EGTESTCD",

        "EGSTRESN",

        "VISITNUM"

    ]

    missing = adeg[required].isna().sum()

    if missing.any():

        raise ValueError(

            f"Missing ADEG values:\n"

            f"{missing[missing > 0]}"

        )

    if adeg["EGSTRESN"].lt(0).any():

        raise ValueError(
            "Negative EG values detected."
        )

    print("✓ ADEG validation passed")


