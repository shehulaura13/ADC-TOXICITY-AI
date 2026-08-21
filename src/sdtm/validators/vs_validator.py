import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",
    "VSSEQ",
    "VSTESTCD",
    "VSORRES",
    "VSDTC"

]


def validate_vs(vs):

    print("\nValidating VS...")

    missing = [c for c in REQUIRED_COLUMNS if c not in vs.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (vs["DOMAIN"] == "VS").all():
        raise ValueError("DOMAIN must equal VS")

    print(f"✓ {len(vs):,} VS records")

    print("✓ VS validation passed\n")
