import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",

    "MHSEQ",

    "MHTERM",

    "MHCAT",

    "MHVAL"

]


def validate_mh(mh: pd.DataFrame):

    print("\nValidating MH...")

    missing = [c for c in REQUIRED_COLUMNS if c not in mh.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (mh["DOMAIN"] == "MH").all():
        raise ValueError("DOMAIN must equal MH")

    if mh["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID")

    print(f"✓ {len(mh):,} MH records")

    print("✓ MH validation passed\n")
