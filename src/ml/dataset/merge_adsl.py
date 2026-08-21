import pandas as pd

from src.utils.merge_utils import safe_merge


def merge_adsl(
    timeline: pd.DataFrame,
    adsl: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge subject-level variables from ADSL
    into the patient-cycle timeline.
    """

    keep = [

        "USUBJID",

        # Demographics
        "AGE",
        "SEX",
        "RACE",

        # Anthropometrics
        "HEIGHT",
        "WEIGHT",
        "BMI",
        "BSA",

        # Disease
        "ECOG",

        "PRIOR_LINES",
        "PRIOR_ANTHRACYCLINE",

        "LIVER_METS",
        "LUNG_METS",
        "BONE_METS",
        "BRAIN_METS",

        # Baseline laboratories
        "ALTBL",
        "ASTBL",
        "ALBBL",
        "ALPBL",
        "BILIBL",
        "ANCBL",
        "PLTBL",
        "LVEFBL"

    ]

    adsl_small = adsl[keep].copy()

    ml = safe_merge(
        timeline,
        adsl_small,
        validate="many_to_one")
    

    required = [
        "AGE",
        "BMI",
        "ECOG",
        "ALTBL",
        "ANCBL"
    ]

    missing = ml[required].isna().sum()

    if missing.any():
        raise ValueError(
            f"Missing ADSL variables:\n{missing[missing > 0]}"
        )

    return ml


    