import pandas as pd

from src.utils.merge_utils import safe_merge
from src.utils.constants import LAB_COLUMNS


def merge_adlb(
    ml: pd.DataFrame,
    adlb: pd.DataFrame
) -> pd.DataFrame:

    keep = [
        "USUBJID",
        "VISITNUM",
        "LBTESTCD",
        "LBSTRESN",
    ]

    missing = set(keep) - set(adlb.columns)

    if missing:
        raise ValueError(
            f"ADLB missing columns: {sorted(missing)}"
        )

    labs = adlb[keep].copy()

    labs = (
        labs
        .pivot_table(
            index=[
                "USUBJID",
                "VISITNUM",
            ],
            columns="LBTESTCD",
            values="LBSTRESN",
            aggfunc="first",
        )
        .reset_index()
    )

    labs = labs.rename(
        columns={
            "VISITNUM": "CYCLE"
        }
    )

    expected_labs = LAB_COLUMNS

    missing = (
        set(expected_labs)
        - set(labs.columns)
    )

    if missing:
        raise ValueError(
            f"Missing laboratory columns: {sorted(missing)}"
        )

    ml = safe_merge(
        ml,
        labs,
        on=[
            "USUBJID",
            "CYCLE",
        ],
        validate="one_to_one",
    )

    required = [
        "ALT",
        "AST",
        "ALB",
        "ANC",
        "ALP",
        "PLAT",
        "BILI",
    ]

    missing = ml[required].isna().sum()

    if missing.any():

        raise ValueError(
            "Missing laboratory values after merge:\n"
            f"{missing[missing > 0]}"
        )

    return ml

