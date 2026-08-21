import pandas as pd


REQUIRED_COLUMNS = [
    "STUDYID",
    "DOMAIN",
    "USUBJID",
    "LBSEQ",
    "VISIT",
    "VISITNUM",
    "LBDTC",
    "LBTESTCD",
    "LBTEST",
    "LBORRES",
    "LBORRESU",
    "LBSTRESN",
    "LBSTRESU",
]

VALID_TEST_CODES = {
    "PLAT",
    "ANC",
    "HGB",
    "ALT",
    "AST",
    "ALP",
    "BILI",
    "ALB",
}


def validate_lb(lb: pd.DataFrame):

    print("\nValidating LB...")

    # Required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in lb.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # DOMAIN
    if not (lb["DOMAIN"] == "LB").all():
        raise ValueError("DOMAIN must be 'LB'.")

    # Lab test codes
    invalid = set(lb["LBTESTCD"]) - VALID_TEST_CODES
    if invalid:
        raise ValueError(f"Invalid LBTESTCD values: {invalid}")

    # Numeric standardized results
    if not pd.to_numeric(lb["LBSTRESN"], errors="coerce").notna().all():
        raise ValueError("LBSTRESN contains non-numeric values.")

    # Missing subject IDs
    if lb["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID.")

    # Missing visit numbers
    if lb["VISITNUM"].isna().any():
        raise ValueError("Missing VISITNUM.")

    # Missing dates
    if lb["LBDTC"].isna().any():
        print("Warning: Some LBDTC values are missing.")

    print(f"✓ {len(lb):,} LB records")
    print("✓ LB validation passed\n")
