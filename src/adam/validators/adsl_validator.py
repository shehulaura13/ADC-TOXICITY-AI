import pandas as pd

REQUIRED_COLUMNS = [

    "STUDYID",
    "USUBJID",

    "AGE",
    "SEX",
    "RACE",

    "ARM",
    "ACTARM",

    "RFSTDTC",
    "RFENDTC",

    "HEIGHT",
    "WEIGHT",
    "BMI",
    "BSA",

    "ECOG",
    "PRIOR_LINES",
    "PRIOR_ANTHRACYCLINE",

    "LIVER_METS",
    "LUNG_METS",
    "BONE_METS",
    "BRAIN_METS",

    "ALTBL",
    "ASTBL",
    "ALBBL",
    "ALPBL",
    "BILIBL",
    "ANCBL",
    "PLTBL",
    "LVEFBL",
    
    "EOSSTT",
    "DCREASON",
    "SAFFL",
    "ITTFL",


]


def validate_adsl(adsl: pd.DataFrame):

    print("\nValidating ADSL...")
 
    # -------------------------
    # Required columns
    # -------------------------
    missing = [c for c in REQUIRED_COLUMNS if c not in adsl.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # -------------------------
    # One row per patient
    # -------------------------
    if not adsl["USUBJID"].is_unique:
        raise ValueError("Duplicate USUBJID values found.")

    # -------------------------
    # Required identifiers
    # -------------------------
    if adsl["USUBJID"].isna().any():
        raise ValueError("Missing USUBJID.")

    if adsl["STUDYID"].isna().any():
        raise ValueError("Missing STUDYID.")

    # -------------------------
    # Demographics
    # -------------------------
    for col in ["AGE", "SEX", "RACE"]:

        if adsl[col].isna().any():
            raise ValueError(f"Missing values in {col}.")

    # -------------------------
    # Anthropometrics
    # -------------------------
    for col in ["HEIGHT", "WEIGHT", "BMI", "BSA"]:

        if adsl[col].isna().any():
            raise ValueError(f"Missing values in {col}.")

    # -------------------------
    # Plausibility checks
    # -------------------------
    if not adsl["AGE"].between(18, 100).all():
        raise ValueError("AGE outside expected range.")

    if not adsl["BMI"].between(10, 60).all():
        raise ValueError("BMI outside expected range.")

    if not adsl["HEIGHT"].between(120, 230).all():
        raise ValueError("HEIGHT outside expected range.")

    if not adsl["WEIGHT"].between(30, 250).all():
        raise ValueError("WEIGHT outside expected range.")
    


    # -------------------------
    # Baseline laboratory values
    # -------------------------

    baseline_vars = [
        "ALTBL",
        "ASTBL",
        "ALBBL",
        "ALPBL",
        "BILIBL",
        "ANCBL",
        "PLTBL",
        "LVEFBL"
    ]

    for col in baseline_vars:

        if adsl[col].isna().any():
            raise ValueError(f"Missing baseline value in {col}.")



    # -------------------------
    # Treatment dates
    # -------------------------
    if adsl["RFSTDTC"].isna().any():
        raise ValueError("Missing RFSTDTC.")

    if adsl["RFENDTC"].isna().any():
        raise ValueError("Missing RFENDTC.")

    print(f"✓ {len(adsl):,} ADSL records")
    print(f"✓ {adsl['USUBJID'].nunique():,} unique patients")
    print("✓ ADSL validation passed\n")


    # -------------------------
    # Treatment summary
    # -------------------------

    for col in ["NDOSES", "CUMDOSE", "AVGDOSE", "MAXDOSELVL"]:

        if adsl[col].isna().any():
            raise ValueError(f"Missing values in {col}.")

    # -------------------------
    # Analysis flags
    # -------------------------

    if not (adsl["SAFFL"] == "Y").all():
        raise ValueError("Invalid SAFFL.")

    if not (adsl["ITTFL"] == "Y").all():
        raise ValueError("Invalid ITTFL.")


