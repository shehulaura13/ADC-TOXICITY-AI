import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "DOMAIN",
    "USUBJID",
    "EGSEQ",
    "EGTESTCD",
    "EGORRES",
    "EGDTC"

]


def validate_eg(eg):

    print("\nValidating EG...")

    missing = [c for c in REQUIRED_COLUMNS if c not in eg.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (eg["DOMAIN"] == "EG").all():
        raise ValueError("DOMAIN must equal EG")

    print(f"✓ {len(eg):,} EG records")

    print("✓ EG validation passed\n")
