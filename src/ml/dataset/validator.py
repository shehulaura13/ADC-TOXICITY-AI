import pandas as pd


def validate_ml_master(
    ml: pd.DataFrame,
) -> None:

    print(
        "Running ML_MASTER validation..."
    )

    required = [
        "USUBJID",
        "CYCLE",

        # demographics / baseline
        "AGE",
        "BMI",

        # current-cycle labs
        "ALT",
        "AST",
        "ALB",
        "ALP",
        "BILI",
        "ANC",
        "PLAT",

        # cardiac
        "LVEF",

        # treatment
        "TREATMENT_GIVEN",
        "EXDOSE",
        "EXDOSEKG",
        "EXDOSELVL",

        # disposition
        "DOSE_DELAY",
        "DISCONTINUE",
        "COMPLETED",

        # tumor
        "RECIST_RESPONSE",
        "PD_FLAG",
        "ORR_FLAG",

        # toxicity
        "ANC_G3",
        "PLT_G3",
        "LIVER_G3",
        "CARDIAC_G3",
        "OTHER_G3",
        "ANY_G3",
        "N_AE",
        "MAX_CTCAE",
    ]

    missing = (
        set(required)
        - set(ml.columns)
    )

    if missing:
        raise ValueError(
            f"Missing ML_MASTER columns: "
            f"{sorted(missing)}"
        )

    # ---------------------------------------------------------
    # Exactly one patient × cycle
    # ---------------------------------------------------------

    if ml.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "Duplicate patient-cycle records."
        )

    # ---------------------------------------------------------
    # Ordering
    # ---------------------------------------------------------

    expected = (
        ml
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )

    if not expected.equals(
        ml.reset_index(drop=True)
    ):

        raise ValueError(
            "ML_MASTER is not ordered "
            "by USUBJID and CYCLE."
        )

    # ---------------------------------------------------------
    # Identifiers
    # ---------------------------------------------------------

    if ml["USUBJID"].isna().any():
        raise ValueError(
            "Missing USUBJID."
        )

    if ml["CYCLE"].isna().any():
        raise ValueError(
            "Missing CYCLE."
        )

    if (ml["CYCLE"] < 0).any():
        raise ValueError(
            "Negative cycle detected."
        )

    # ---------------------------------------------------------
    # Labs
    # ---------------------------------------------------------

    labs = [
        "ALT",
        "AST",
        "ALB",
        "ALP",
        "BILI",
        "ANC",
        "PLAT",
        "LVEF",
    ]

    for col in labs:

        if ml[col].isna().any():
            raise ValueError(
                f"Missing {col}."
            )

        if (ml[col] < 0).any():
            raise ValueError(
                f"Negative {col} detected."
            )

    # ---------------------------------------------------------
    # Exposure
    #
    # Missing EXDOSE is NOT allowed after merge because
    # merge_adex converts non-treated visits to zero.
    # ---------------------------------------------------------

    if ml["EXDOSE"].isna().any():
        raise ValueError(
            "Missing EXDOSE after ADEX merge."
        )

    if ml["EXDOSEKG"].isna().any():
        raise ValueError(
            "Missing EXDOSEKG after ADEX merge."
        )

    if ml["EXDOSELVL"].isna().any():
        raise ValueError(
            "Missing EXDOSELVL after ADEX merge."
        )

    if (ml["EXDOSE"] < 0).any():
        raise ValueError(
            "Negative EXDOSE."
        )

    if (ml["EXDOSEKG"] < 0).any():
        raise ValueError(
            "Negative EXDOSEKG."
        )

    # ---------------------------------------------------------
    # Treatment consistency
    # ---------------------------------------------------------

    bad = (
        (ml["TREATMENT_GIVEN"] == 1)
        & (ml["EXDOSE"] <= 0)
    )

    if bad.any():
        raise ValueError(
            "Treatment given but EXDOSE is zero."
        )

    bad = (
        (ml["TREATMENT_GIVEN"] == 0)
        & (ml["EXDOSE"] > 0)
    )

    if bad.any():
        raise ValueError(
            "Treatment not given but EXDOSE is positive."
        )

    # ---------------------------------------------------------
    # Baseline
    # ---------------------------------------------------------

    baseline = ml["CYCLE"] == 0

    if (
        ml.loc[
            baseline,
            "TREATMENT_GIVEN"
        ] != 0
    ).any():

        raise ValueError(
            "Baseline marked as treated."
        )

    # ---------------------------------------------------------
    # Delay
    # ---------------------------------------------------------

    bad = (
        (ml["DOSE_DELAY"] == 1)
        & (ml["TREATMENT_GIVEN"] == 1)
    )

    if bad.any():
        raise ValueError(
            "Cycle marked as delayed but treatment was given."
        )

    bad = (
        (ml["DOSE_DELAY"] == 1)
        & (ml["DISCONTINUE"] == 1)
    )

    if bad.any():
        raise ValueError(
            "Cycle cannot simultaneously be a delay "
            "and discontinuation."
        )

    # ---------------------------------------------------------
    # Discontinuation
    # ---------------------------------------------------------

    bad = (
        (ml["DISCONTINUE"] == 1)
        & (ml["TREATMENT_GIVEN"] == 1)
    )

    if bad.any():
        raise ValueError(
            "Discontinued cycle has treatment."
        )

    # ---------------------------------------------------------
    # RECIST
    # ---------------------------------------------------------

    valid_recist = {
        "CR",
        "PR",
        "SD",
        "PD",
        "NE",
    }

    if ml["RECIST_RESPONSE"].isna().any():

        raise ValueError(
            "Missing RECIST response."
        )

    invalid = ~ml[
        "RECIST_RESPONSE"
    ].isin(valid_recist)

    if invalid.any():
        raise ValueError(
            "Invalid RECIST response."
        )

    # ---------------------------------------------------------
    # RECIST helper flags
    # ---------------------------------------------------------

    expected_pd = (
        ml["RECIST_RESPONSE"] == "PD"
    ).astype(int)

    if not (
        expected_pd.values
        == ml["PD_FLAG"].values
    ).all():

        raise ValueError(
            "PD_FLAG inconsistent with RECIST."
        )

    expected_orr = (
        ml["RECIST_RESPONSE"]
        .isin(["PR", "CR"])
    ).astype(int)

    if not (
        expected_orr.values
        == ml["ORR_FLAG"].values
    ).all():

        raise ValueError(
            "ORR_FLAG inconsistent with RECIST."
        )

    # ---------------------------------------------------------
    # Toxicity
    # ---------------------------------------------------------

    tox = [
        "ANC_G3",
        "PLT_G3",
        "LIVER_G3",
        "CARDIAC_G3",
        "OTHER_G3",
        "ANY_G3",
        "N_AE",
        "MAX_CTCAE",
    ]

    if ml[tox].isna().any().any():

        missing_tox = (
            ml[tox]
            .isna()
            .sum()
        )

        raise ValueError(
            f"Missing toxicity values:\n"
            f"{missing_tox[missing_tox > 0]}"
        )

    # ---------------------------------------------------------
    # Toxicity indicators must be 0/1
    # ---------------------------------------------------------

    indicators = [
        "ANC_G3",
        "PLT_G3",
        "LIVER_G3",
        "CARDIAC_G3",
        "OTHER_G3",
        "ANY_G3",
        "PD_FLAG",
        "ORR_FLAG",
        "DOSE_DELAY",
        "DISCONTINUE",
        "COMPLETED",
        "TREATMENT_GIVEN",
    ]

    for col in indicators:

        if not ml[col].isin(
            [0, 1]
        ).all():

            raise ValueError(
                f"{col} contains values other than 0/1."
            )

    print(
        "ML_MASTER validation passed."
    )


