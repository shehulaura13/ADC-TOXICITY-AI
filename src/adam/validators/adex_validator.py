import pandas as pd


REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",

    "USUBJID",

    "EXSEQ",

    "VISIT",
    "VISITNUM",

    "EXSTDTC",

    "EXTRT",

    "EXDOSE",
    "EXDOSEKG",
    "EXDOSELVL",

    "EXDELAY",
    "EXREDUCE",

    "EXDISC",
    "EXREASON",

    "AGE",
    "SEX",
    "RACE",

    "BMI",
    "BSA",

    "ECOG",

    "ARM",
    "ACTARM",

    "SAFFL",
    "ITTFL",

]


def validate_adex(adex):

    print("\nValidating ADAE...")

    missing = [

        c

        for c in REQUIRED_COLUMNS

        if c not in adex.columns

    ]

    if missing:

        raise ValueError(

            f"Missing columns: {missing}"

        )

    if adex["USUBJID"].isna().any():

        raise ValueError(

            "Missing USUBJID."

        )

    if adex["EXSEQ"].isna().any():

        raise ValueError(

            "Missing EXSEQ."

        )

    print(

        f"✓ {len(adex):,} ADEX records"

    )

    print(

        f"✓ {adex['USUBJID'].nunique():,} unique patients"

    )

    print(

        "✓ ADEX validation passed\n"

    )


