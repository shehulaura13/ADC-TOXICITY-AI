import pandas as pd


REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",

    "USUBJID",

    "VISIT",
    "VISITNUM",

    "LBDTC",

    "LBTESTCD",
    "LBTEST",

    "LBSTRESN",
    "LBSTRESU",

    "AGE",
    "SEX",
    "RACE",

    "BMI",
    "BSA",

    "ECOG",

    "ALTBL",
    "ASTBL",
    "ALBBL",
    "ALPBL",
    "BILIBL",
    "ANCBL",
    "PLTBL",
    "LVEFBL",

    
    "SAFFL",
    "ITTFL"

]


def validate_adlb(adlb: pd.DataFrame):

    print("\nValidating ADLB...")

    missing = [

        c

        for c in REQUIRED_COLUMNS

        if c not in adlb.columns

    ]

    if missing:

        raise ValueError(f"Missing columns: {missing}")

    if adlb["USUBJID"].isna().any():

        raise ValueError("Missing USUBJID.")

    if adlb["LBSTRESN"].isna().any():

        raise ValueError("Missing laboratory values.")

    if adlb["VISITNUM"].isna().any():

        raise ValueError("Missing VISITNUM.")

    if (adlb["VISITNUM"] < 0).any():

        raise ValueError("Negative VISITNUM.")

    print(f"✓ {len(adlb):,} ADLB records")

    print(f"✓ {adlb['USUBJID'].nunique():,} unique patients")

    print("✓ ADLB validation passed\n")
