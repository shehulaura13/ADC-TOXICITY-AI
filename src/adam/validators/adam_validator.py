def validate_adam(adsl, adlb, adae, adex, adeg):

    print("\n========== ADaM PACKAGE VALIDATION ==========\n")

    # -------------------------------------------------
    # Subject existence
    # -------------------------------------------------

    adsl_ids = set(adsl.USUBJID)
   

    if not set(adlb.USUBJID).issubset(adsl_ids):
        raise ValueError("ADLB contains patients not present in ADSL.")

    if not set(adae.USUBJID).issubset(adsl_ids):
        raise ValueError("ADAE contains patients not present in ADSL.")

    if not set(adex.USUBJID).issubset(adsl_ids):
        raise ValueError("ADEX contains patients not present in ADSL.")

    print("✓ Subject consistency")

    # -------------------------------------------------
    # Duplicate keys
    # -------------------------------------------------

    if adsl.USUBJID.duplicated().any():
        raise ValueError("Duplicate USUBJID in ADSL.")

    if adae.duplicated(["USUBJID", "AESEQ"]).any():
        raise ValueError("Duplicate AESEQ.")

    if adex.duplicated(["USUBJID", "EXSEQ"]).any():
        raise ValueError("Duplicate EXSEQ.")

    if adlb.duplicated(["USUBJID", "LBSEQ"]).any():
        raise ValueError("Duplicate LBSEQ.")

    print("✓ Unique primary keys")

    # -------------------------------------------------
    # ARM consistency
    # -------------------------------------------------

    for df, name in [

        (adae, "ADAE"),
        (adex, "ADEX")

    ]:

        merged = df.merge(

            adsl[["USUBJID", "ARM", "ACTARM"]],

            on="USUBJID",

            suffixes=("_DF", "_ADSL")

        )

        if not (merged["ARM_DF"] == merged["ARM_ADSL"]).all():
            raise ValueError(f"ARM mismatch in {name}")

        if not (merged["ACTARM_DF"] == merged["ACTARM_ADSL"]).all():
            raise ValueError(f"ACTARM mismatch in {name}")

    print("✓ Treatment consistency")

    # -------------------------------------------------
    # Visits
    # -------------------------------------------------

    if adlb["VISITNUM"].isna().any():
        raise ValueError("Missing VISITNUM in ADLB.")

    if adae["VISITNUM"].isna().any():
        raise ValueError("Missing VISITNUM in ADAE.")

    if adex["VISITNUM"].isna().any():
        raise ValueError("Missing VISITNUM in ADEX.")

    print("✓ Visit identifiers verified")

    # -------------------------------------------------
    # Missing IDs
    # -------------------------------------------------

    datasets = {

        "ADSL": adsl,
        "ADLB": adlb,
        "ADAE": adae,
        "ADEX": adex

    }

    for name, df in datasets.items():

        if df["USUBJID"].isna().any():
            raise ValueError(f"Missing USUBJID in {name}")

    print("✓ No missing identifiers")

    print("\n✓✓✓ ADaM package validation PASSED ✓✓✓\n")


