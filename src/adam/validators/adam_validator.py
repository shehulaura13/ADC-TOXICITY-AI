def validate_adam(
    adsl,
    adlb,
    adae,
    adex,
    adeg,
):

    print(
        "\n========== ADaM PACKAGE VALIDATION =========="
    )

    # -------------------------------------------------
    # ADSL = one row per subject
    # -------------------------------------------------

    if adsl["USUBJID"].isna().any():
        raise ValueError(
            "ADSL: missing USUBJID"
        )

    if not adsl["USUBJID"].is_unique:
        raise ValueError(
            "ADSL: duplicate subjects"
        )

    adsl_ids = set(adsl["USUBJID"])

    # -------------------------------------------------
    # Subject traceability
    # -------------------------------------------------

    datasets = {
        "ADLB": adlb,
        "ADAE": adae,
        "ADEX": adex,
        "ADEG": adeg,
    }

    for name, df in datasets.items():

        if df["USUBJID"].isna().any():
            raise ValueError(
                f"{name}: missing USUBJID"
            )

        if not set(df["USUBJID"]).issubset(
            adsl_ids
        ):
            raise ValueError(
                f"{name}: subject missing from ADSL"
            )

    # -------------------------------------------------
    # Unique sequence keys
    # -------------------------------------------------

    keys = {
        "ADLB": (adlb, "LBSEQ"),
        "ADAE": (adae, "AESEQ"),
        "ADEX": (adex, "EXSEQ"),
        "ADEG": (adeg, "EGSEQ"),
    }

    for name, (df, seq) in keys.items():

        if df.duplicated(
            ["USUBJID", seq]
        ).any():

            raise ValueError(
                f"{name}: duplicate {seq}"
            )

    # -------------------------------------------------
    # Visit identifiers
    # -------------------------------------------------

    for name, df in datasets.items():

        if "VISITNUM" in df.columns:

            if df["VISITNUM"].isna().any():
                raise ValueError(
                    f"{name}: missing VISITNUM"
                )

            if (df["VISITNUM"] < 0).any():
                raise ValueError(
                    f"{name}: negative VISITNUM"
                )

    # -------------------------------------------------
    # Baseline variables
    # -------------------------------------------------

    baseline = [
        "ALTBL",
        "ASTBL",
        "ALBBL",
        "ALPBL",
        "BILIBL",
        "ANCBL",
        "PLTBL",
        "LVEFBL",
    ]

    missing = (
        set(baseline)
        - set(adsl.columns)
    )

    if missing:
        raise ValueError(
            f"ADSL: missing baseline variables "
            f"{sorted(missing)}"
        )

    if adsl[baseline].isna().any().any():
        raise ValueError(
            "ADSL: missing baseline values"
        )

    # -------------------------------------------------
    # Analysis flags
    # -------------------------------------------------

    for flag in ["SAFFL", "ITTFL"]:

        if flag not in adsl.columns:
            raise ValueError(
                f"ADSL: missing {flag}"
            )

        if not adsl[flag].isin(["Y", "N"]).all():
            raise ValueError(
                f"ADSL: invalid {flag}"
            )

    # -------------------------------------------------
    # Basic values
    # -------------------------------------------------

    if not adae["AETOXGR"].between(
        1, 5
    ).all():
        raise ValueError(
            "ADAE: invalid CTCAE grade"
        )

    if (adex["EXDOSE"] <= 0).any():
        raise ValueError(
            "ADEX: non-positive administered dose"
        )

    if not adeg["EGSTRESN"].between(
        0, 100
    ).all():
        raise ValueError(
            "ADEG: invalid LVEF"
        )

    print("✓ Subject traceability")
    print("✓ Unique keys")
    print("✓ Visits")
    print("✓ Baseline values")
    print("✓ Analysis flags")
    print("✓ ADaM package validation passed\n")



