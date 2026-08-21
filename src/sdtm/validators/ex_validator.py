import pandas as pd


REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",

    "EXSEQ",

    "EXTRT",
    "EXDOSE",
    "EXDOSU",

    "EXROUTE",

    "EXDOSFRQ",

    "EXSTDTC",

    "VISIT",
    "VISITNUM"

]


def validate_ex(ex: pd.DataFrame):

    print("\nValidating EX...")

    missing = [c for c in REQUIRED_COLUMNS if c not in ex.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (ex["DOMAIN"] == "EX").all():
        raise ValueError("DOMAIN must be EX")

    if ex["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID")

    if ex["EXSTDTC"].isna().any():
        print("Warning: Missing EXSTDTC")

    if (ex["EXDOSE"] < 0).any():
        raise ValueError("Negative doses found")

    print(f"✓ {len(ex):,} EX records")

    print("✓ EX validation passed\n")
