import pandas as pd

from src.utils.merge_utils import safe_merge


def merge_adeg(
    ml: pd.DataFrame,
    adeg: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge cardiac assessments (LVEF)
    into ML_MASTER.
    """

    keep = [

        "USUBJID",

        "VISITNUM",

        "EGTESTCD",

        "EGSTRESN"

    ]

    eg = adeg[keep].copy()

    eg = eg[
        eg["EGTESTCD"] == "LVEF"
    ]

    eg = eg.rename(
        columns={
            "VISITNUM": "CYCLE",
            "EGSTRESN": "LVEF"
        }
    )

    eg = eg[
        [
            "USUBJID",
            "CYCLE",
            "LVEF"
        ]
    ]

    ml = safe_merge(

        ml,

        eg,

        on=[
            "USUBJID",
            "CYCLE"
        ],

        validate="one_to_one"

    )

    if ml["LVEF"].isna().any():

        raise ValueError(
            "Missing LVEF values after ADEG merge."
        )

    return ml


