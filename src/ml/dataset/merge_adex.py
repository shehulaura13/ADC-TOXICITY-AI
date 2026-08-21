import pandas as pd

from src.utils.merge_utils import safe_merge


def merge_adex(
    ml: pd.DataFrame,
    adex: pd.DataFrame,
) -> pd.DataFrame:

    keep = [
        "USUBJID",
        "VISITNUM",
        "EXDOSE",
        "EXDOSEKG",
        "EXDOSELVL",
    ]

    missing = set(keep) - set(adex.columns)

    if missing:
        raise ValueError(
            f"ADEX missing columns: {sorted(missing)}"
        )

    exposure = (
        adex[keep]
        .copy()
        .rename(
            columns={
                "VISITNUM": "CYCLE",
            }
        )
    )

    if exposure.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "ADEX contains duplicate "
            "patient-cycle exposure records."
        )

    ml = safe_merge(
        ml,
        exposure,
        on=[
            "USUBJID",
            "CYCLE",
        ],
        validate="one_to_one",
    )

    # No ADEX row = no administered dose
    ml["TREATMENT_GIVEN"] = (
        ml["EXDOSE"].notna()
    ).astype(int)

    ml["EXDOSE"] = ml["EXDOSE"].fillna(0.0)

    ml["EXDOSEKG"] = (
        ml["EXDOSEKG"]
        .fillna(0.0)
    )

    ml["EXDOSELVL"] = (
        ml["EXDOSELVL"]
        .fillna("NONE")
    )

    return ml

