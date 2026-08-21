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

    "AESTDTC",

    "VISIT",
    "VISITNUM",

]


def validate_ae(ae: pd.DataFrame):

    print("\nValidating AE...")

    missing = [c for c in REQUIRED_COLUMNS if c not in ae.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (ae["DOMAIN"] == "AE").all():
        raise ValueError("DOMAIN must equal AE")

    if ae["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID")

    if (ae["AETOXGR"] <= 0).any():
        raise ValueError("Invalid CTCAE grade")

    print(f"✓ {len(ae):,} AE records")

    print("✓ AE validation passed\n")
