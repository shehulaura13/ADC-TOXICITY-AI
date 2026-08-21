import pandas as pd

from src.utils.config import ADAM_DATA

from src.adam.adsl_derivations import (
    derive_vs,
    derive_mh,
    derive_baseline_eg,
    derive_baseline_lb,
    derive_exposure,
    derive_disposition
)

from src.adam.validators.adsl_validator import validate_adsl

def safe_merge(left, right):

    before = len(left)

    merged = left.merge(

        right,

        on="USUBJID",

        how="left",

        validate="one_to_one"

    )

    if len(merged) != before:
        raise ValueError("Row count changed after merge.")

    if not merged["USUBJID"].is_unique:
        raise ValueError("Duplicate USUBJID detected.")

    return merged

def build_backbone(dm):

    return dm[

        [

            "STUDYID",

            "USUBJID",

            "AGE",

            "SEX",

            "RACE",

            "ARM",

            "ACTARM",

            "RFSTDTC",

            "RFENDTC"

        ]

    ].copy()

def build_adsl(dm, mh, vs, lb, eg,ex,ds):

    adsl = build_backbone(dm)

    expected = adsl["USUBJID"].nunique()

   


    adsl = safe_merge(

        adsl,

        derive_vs(vs)

    )

    assert adsl["USUBJID"].nunique() == expected

    adsl = safe_merge(

        adsl,

        derive_mh(mh)

    )

    assert adsl["USUBJID"].nunique() == expected


    adsl = safe_merge(
    adsl,
    derive_baseline_lb(lb)
)

    assert adsl["USUBJID"].nunique() == expected

    adsl = safe_merge(
    adsl,
    derive_baseline_eg(eg)
)

    assert adsl["USUBJID"].nunique() == expected


    adsl = safe_merge(
    adsl,
    derive_exposure(ex)
)

    assert adsl["USUBJID"].nunique() == expected
    adsl = safe_merge(
    adsl,
    derive_disposition(ds)
)

    assert adsl["USUBJID"].nunique() == expected


    adsl["SAFFL"] = "Y"
    adsl["ITTFL"] = "Y"

    return adsl





def save_adsl(adsl):

    output = ADAM_DATA / "adsl.csv"

    adsl.to_csv(

        output,

        index=False

    )

    print(f"Saved {len(adsl):,} ADSL records")

def generate_adsl(dm, mh, vs, lb, eg,ex,ds):

    adsl = build_adsl(

        dm,

        mh,

        vs,

        lb,

        eg,
        ex,
        ds

    )

    validate_adsl(adsl)

    save_adsl(adsl)

    return adsl


