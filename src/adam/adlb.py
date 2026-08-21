import pandas as pd

from src.utils.config import ADAM_DATA
from src.adam.validators.adlb_validator import validate_adlb


def safe_merge(left, right):

    before = len(left)

    merged = left.merge(
        right,
        on="USUBJID",
        how="left",
        validate="many_to_one"
    )

    if len(merged) != before:
        raise ValueError("Merge changed row count.")

    return merged


def build_adlb(lb, adsl):

    keep = [

        "USUBJID",

        "AGE",
        "SEX",
        "RACE",

        "BMI",
        "BSA",

        "ECOG",

        "ALTBL",
        "ASTBL",
        "ALBBL",
        "ALPBL",
        "BILIBL",
        "ANCBL",
        "PLTBL",
        "LVEFBL",
        "SAFFL",
        "ITTFL"

    ]

    adsl_small = adsl[keep].copy()

    adlb = safe_merge(lb, adsl_small)

    return adlb


def save_adlb(adlb):

    output = ADAM_DATA / "adlb.csv"

    adlb.to_csv(output, index=False)

    print(f"Saved {len(adlb):,} ADLB records")


def generate_adlb(lb, adsl):

    adlb = build_adlb(lb, adsl)

    validate_adlb(adlb)

    save_adlb(adlb)

    return adlb

