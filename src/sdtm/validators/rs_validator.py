import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",

    "RSSEQ",

    "RSTESTCD",

    "RSORRES",

    "RSDTC"

]


def validate_rs(rs: pd.DataFrame):

    print("\nValidating RS...")

    missing = [c for c in REQUIRED_COLUMNS if c not in rs.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (rs["DOMAIN"] == "RS").all():
        raise ValueError("DOMAIN must equal RS")

    print(f"✓ {len(rs):,} RS records")

    print("✓ RS validation passed\n")
