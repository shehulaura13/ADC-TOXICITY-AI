import pandas as pd

from src.utils.merge_utils import safe_merge


def merge_ds(
    ml: pd.DataFrame,
    ds: pd.DataFrame,
) -> pd.DataFrame:

    keep = [
        "USUBJID",
        "VISITNUM",
        "DSDECOD",
        "DSTERM",
    ]

    missing = set(keep) - set(ds.columns)

    if missing:
        raise ValueError(
            f"DS missing columns: {sorted(missing)}"
        )

    disposition = (
        ds[keep]
        .copy()
        .rename(
            columns={
                "VISITNUM": "CYCLE",
            }
        )
    )

    if disposition.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "DS contains duplicate "
            "patient-cycle disposition records."
        )

    ml = safe_merge(
        ml,
        disposition,
        on=[
            "USUBJID",
            "CYCLE",
        ],
        validate="one_to_one",
    )

    ml["DISCONTINUE"] = (
        ml["DSDECOD"].isin(
            [
                "PROGRESSIVE DISEASE",
                "ADVERSE EVENT",
                "TREATMENT DISCONTINUED",
            ]
        )
    ).astype(int)

    ml["COMPLETED"] = (
        ml["DSDECOD"] == "COMPLETED"
    ).astype(int)

    # No DS event at a given cycle
    ml["DSDECOD"] = ml["DSDECOD"].fillna("")
    ml["DSTERM"] = ml["DSTERM"].fillna("")

    return ml

