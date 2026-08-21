import pandas as pd

from src.utils.config import ADAM_DATA
from src.utils.merge_utils import safe_merge

from src.adam.validators.adae_validator import validate_adae
def build_adae(ae, adsl):

    keep = [

        "USUBJID",

        "AGE",
        "SEX",
        "RACE",

        "BMI",
        "BSA",

        "ECOG",
        "ARM",
        "ACTARM",

        "SAFFL",
        "ITTFL"

    ]

    adsl_small = adsl[keep].copy()

    adae = safe_merge(

        ae,

        adsl_small,

        validate="many_to_one"

    )

    return adae
def save_adae(adae):

    output = ADAM_DATA / "adae.csv"

    adae.to_csv(

        output,

        index=False

    )

    print(f"Saved {len(adae):,} ADAE records")
def generate_adae(ae, adsl):

    adae = build_adae(

        ae,

        adsl

    )

    validate_adae(

        adae

    )

    save_adae(

        adae

    )

    return adae


