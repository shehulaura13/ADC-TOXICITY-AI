import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",

    "USUBJID",

    "AESEQ",

    "AETERM",
    "AEDECOD",

    "AESEV",
    "AETOXGR",

    "VISIT",
    "VISITNUM",

    "AGE",
    "SEX",
    "RACE",

    "BMI",
    "BSA",

    "ECOG",

    "SAFFL",
    "ITTFL"

]


def validate_adae(adae):

    print("\nValidating ADAE...")

    missing = [

        c

        for c in REQUIRED_COLUMNS

        if c not in adae.columns

    ]

    if missing:

        raise ValueError(

            f"Missing columns: {missing}"

        )

    if adae["USUBJID"].isna().any():

        raise ValueError(

            "Missing USUBJID."

        )

    if adae["AESEQ"].isna().any():

        raise ValueError(

            "Missing AESEQ."

        )

    print(

        f"✓ {len(adae):,} ADAE records"

    )

    print(

        f"✓ {adae['USUBJID'].nunique():,} unique patients"

    )

    print(

        "✓ ADAE validation passed\n"

    )


