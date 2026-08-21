import pandas as pd

from src.utils.merge_utils import safe_merge
from src.utils.config import ADAM_DATA


def create_adeg(
    eg: pd.DataFrame,
    adsl: pd.DataFrame
) -> pd.DataFrame:
    """
    Create ADEG (Analysis ECG/Cardiac Assessment Dataset).
    """

    keep = [

        "STUDYID",
        "DOMAIN",

        "USUBJID",

        "EGSEQ",

        "EGTESTCD",
        "EGTEST",

        "EGSTRESN",

        "EGDTC",

        "VISIT",
        "VISITNUM"

    ]

    adeg = eg[keep].copy()

    adsl_keep = [

        "USUBJID",

        "AGE",
        "SEX",
        "RACE",

        "BMI",
        "BSA",

        "ECOG",

        "SAFFL",
        "ITTFL"

    ]

    adsl_small = adsl[adsl_keep].copy()

    adeg = safe_merge(

        adeg,

        adsl_small,

        validate="many_to_one"

    )

    return adeg


def save_adeg(adeg: pd.DataFrame):

    output = ADAM_DATA / "adeg.csv"

    adeg.to_csv(
        output,     
        index=False
    )

    print(f"Saved {len(adeg):,} ADEG records")


