import pandas as pd


def build_timeline(adlb: pd.DataFrame) -> pd.DataFrame:
    """
    Build the complete clinical patient × cycle backbone.

    ADLB contains multiple rows per cycle because each clinical
    visit has multiple laboratory measurements.

    Therefore we reduce ADLB to exactly one row per:
        USUBJID + VISITNUM

    IMPORTANT:
        This does NOT remove clinical visits/cycles.
        It only removes duplicate laboratory TEST rows
        belonging to the same visit.
    """

    required = [
        "USUBJID",
        "VISITNUM",
        "VISIT",
        "LBDTC",
    ]

    missing = set(required) - set(adlb.columns)

    if missing:
        raise ValueError(
            f"ADLB missing timeline columns: {sorted(missing)}"
        )

    timeline = (
        adlb[
            [
                "USUBJID",
                "VISITNUM",
                "VISIT",
                "LBDTC",
            ]
        ]
        .drop_duplicates(
            subset=["USUBJID", "VISITNUM"]
        )
        .copy()
    )

    timeline = timeline.rename(
        columns={
            "VISITNUM": "CYCLE",
            "LBDTC": "VISIT_DATE",
        }
    )

    timeline["CYCLE"] = timeline["CYCLE"].astype(int)

    timeline = (
        timeline
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )

    # Exactly one row per patient × cycle
    if timeline.duplicated(
        ["USUBJID", "CYCLE"]
    ).any():

        raise ValueError(
            "Duplicate patient-cycle records remain "
            "after timeline construction."
        )

    return timeline



