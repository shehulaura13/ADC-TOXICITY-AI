import pandas as pd

from src.utils.merge_utils import safe_merge


def merge_rs(
    ml: pd.DataFrame,
    rs: pd.DataFrame,
) -> pd.DataFrame:

    keep = [
        "USUBJID",
        "VISITNUM",
        "RSORRES",
        "RSSTRESC",
        "PCT_CHANGE",
    ]

    missing = set(keep) - set(rs.columns)

    if missing:
        raise ValueError(
            f"RS missing columns: {sorted(missing)}"
        )

    response = (
        rs[keep]
        .copy()
        .rename(
            columns={
                "VISITNUM": "CYCLE",
                "RSORRES": "RECIST_RESPONSE",
                "RSSTRESC": "RECIST_RESPONSE_STD",
                "PCT_CHANGE": "PCT_CHANGE_FROM_BASELINE",
            }
        )
    )

    if response.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "RS contains duplicate "
            "patient-cycle response records."
        )

    ml = safe_merge(
        ml,
        response,
        on=[
            "USUBJID",
            "CYCLE",
        ],
        validate="one_to_one",
    )

    ml["PD_FLAG"] = (
        ml["RECIST_RESPONSE"] == "PD"
    ).astype(int)

    ml["ORR_FLAG"] = (
        ml["RECIST_RESPONSE"].isin(
            ["PR", "CR"]
        )
    ).astype(int)

    return ml

