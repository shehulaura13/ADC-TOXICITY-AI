import pandas as pd


REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",

    "DSSEQ",

    "DSTERM",
    "DSDECOD",
    "DSCAT",

    "DSSTDTC",

    "VISIT",
    "VISITNUM"

]


def validate_ds(ds: pd.DataFrame):

    print("\nValidating DS...")

    missing = [c for c in REQUIRED_COLUMNS if c not in ds.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (ds["DOMAIN"] == "DS").all():
        raise ValueError("DOMAIN must equal DS")

    if ds["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID")

    if ds["DSSTDTC"].isna().any():
        print("Warning: Missing DSSTDTC")

    print(f"✓ {len(ds):,} DS records")

    print("✓ DS validation passed\n")
