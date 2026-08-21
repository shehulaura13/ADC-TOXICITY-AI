import pandas as pd

from src.utils.config import ADAM_DATA
from src.utils.merge_utils import safe_merge

from src.adam.validators.adex_validator import validate_adex

def build_adex(ex, adsl):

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
        "ITTFL",

    ]

    adsl_small = adsl[keep].copy()

    adex = safe_merge(

        ex,

        adsl_small,

        validate="many_to_one"

    )

    return adex
def save_adex(adex):

    output = ADAM_DATA / "adex.csv"

    adex.to_csv(

        output,

        index=False

    )

    print(f"Saved {len(adex):,} ADEX records")
def generate_adex(ex, adsl):

    adex = build_adex(

        ex,

        adsl,

    )

    validate_adex(

        adex

    )

    save_adex(

        adex

    )

    return adex
