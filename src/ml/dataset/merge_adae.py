import pandas as pd

from src.utils.merge_utils import safe_merge
from src.utils.constants import TOXICITY_MAP

TOXICITY_MAP = TOXICITY_MAP

  
def merge_adae(
    ml: pd.DataFrame,
    adae: pd.DataFrame
) -> pd.DataFrame:
    keep = [

    "USUBJID",

    "VISITNUM",

    "AEDECOD",

    "AETOXGR"

]

    ae = adae[keep].copy()
    ae = ae.rename(
    columns={
        "VISITNUM": "CYCLE"
    }
)
    
    ae["AEDECOD"] = (ae["AEDECOD"].str.strip().str.upper())
    
    ae["TOXICITY"] = (
    ae["AEDECOD"]
      .map(TOXICITY_MAP)
      .fillna("OTHER"))
  

    ae["GRADE34"] = (ae["AETOXGR"] >= 3).astype(int)

    summary = (

    ae

    .groupby(

        [
            "USUBJID",
            "CYCLE",
            "TOXICITY"
        ]

    )["GRADE34"]

    .max()

    .unstack(fill_value=0)

    .reset_index()

)
    summary = summary.rename(

    columns={

        "ANC": "ANC_G3",

        "PLT": "PLT_G3",

        "LIVER": "LIVER_G3",

        "CARDIAC": "CARDIAC_G3",

        "OTHER": "OTHER_G3"

    })

    print("summary columns:" , summary.columns.tolist())

    expected = [
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
    "CARDIAC_G3",
    "OTHER_G3",
]

    for col in expected:
     if col not in summary.columns:
        summary[col] = 0

    summary["ANY_G3"] = summary[
    expected
    ].max(axis=1)

   
    max_grade = (

    ae

    .groupby(

        [

            "USUBJID",

            "CYCLE"

        ]

    )["AETOXGR"]

    .max()

    .reset_index(name="MAX_CTCAE")

)
    n_ae = (

    ae

    .groupby(

        [

            "USUBJID",

            "CYCLE"

        ]

    )

    .size()

    .reset_index(name="N_AE")

)
    summary = safe_merge(
    summary,
    max_grade,
    on=["USUBJID", "CYCLE"],
    validate="one_to_one"
)

    summary = safe_merge(
    summary,
    n_ae,
    on=["USUBJID", "CYCLE"],
    validate="one_to_one"
)
    ml = safe_merge(

    ml,

    summary,

    on=[

        "USUBJID",

        "CYCLE"

    ],

    validate="one_to_one"

)
    tox_cols = [

    "ANC_G3",

    "PLT_G3",

    "LIVER_G3",

    "CARDIAC_G3",

    "OTHER_G3",

    "ANY_G3",

    "N_AE"

]

    ml[tox_cols] = ml[tox_cols].fillna(0)

    ml["MAX_CTCAE"] = ml["MAX_CTCAE"].fillna(0)

    return ml

