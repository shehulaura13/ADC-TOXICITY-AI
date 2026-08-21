import pandas as pd

def derive_vs(vs):

    vs = vs.copy()

    vs = (
        vs
        .pivot(
            index="USUBJID",
            columns="VSTESTCD",
            values="VSSTRESN"
        )
        .reset_index()
    )

    vs = vs.rename(columns={

        "HEIGHT": "HEIGHT",

        "WEIGHT": "WEIGHT",

        "BMI": "BMI",

        "BSA": "BSA"

    })

    print(vs.columns.tolist())
    print(vs.head())

    return vs[
        [
            "USUBJID",
            "HEIGHT",
            "WEIGHT",
            "BMI",
            "BSA"
        ]
    ]
def derive_mh(mh):

    mh = mh.copy()

    mh = (
        mh
        .pivot(
            index="USUBJID",
            columns="MHTERM",
            values="MHVAL"
        )
        .reset_index()
    )

    rename = {

        "ECOG Performance Status": "ECOG",

        "Prior Therapy Lines": "PRIOR_LINES",

        "Prior Anthracycline": "PRIOR_ANTHRACYCLINE",

        "Liver Metastases": "LIVER_METS",

        "Lung Metastases": "LUNG_METS",

        "Bone Metastases": "BONE_METS",

        "Brain Metastases": "BRAIN_METS"

    }

    mh = mh.rename(columns=rename)

    # Patients without these conditions become NO
    yes_no = [
        "PRIOR_ANTHRACYCLINE",
        "LIVER_METS",
        "LUNG_METS",
        "BONE_METS",
        "BRAIN_METS"
    ]

    for c in yes_no:

        if c in mh.columns:
            mh[c] = mh[c].fillna("NO")

    return mh

def derive_baseline_lb(lb):

    lb = lb.copy()

    # Baseline only
    lb = lb[lb["VISITNUM"] == 0]

    lb = (
        lb
        .pivot(
            index="USUBJID",
            columns="LBTESTCD",
            values="LBSTRESN"
        )
        .reset_index()
    )

    lb = lb.rename(columns={

        "ALT": "ALTBL",
        "AST": "ASTBL",
        "ALB": "ALBBL",
        "ALP": "ALPBL",
        "BILI": "BILIBL",
        "ANC": "ANCBL",
        "PLAT": "PLTBL"

    })

    return lb[
        [
            "USUBJID",
            "ALTBL",
            "ASTBL",
            "ALBBL",
            "ALPBL",
            "BILIBL",
            "ANCBL",
            "PLTBL"
        ]
    ]
def derive_baseline_eg(eg):

    eg = eg.copy()

    eg = eg[eg["VISITNUM"] == 0]

    eg = (
        eg
        .pivot(
            index="USUBJID",
            columns="EGTESTCD",
            values="EGSTRESN"
        )
        .reset_index()
    )

    eg = eg.rename(columns={

        "LVEF": "LVEFBL"

    })

    return eg[
        [
            "USUBJID",
            "LVEFBL"
        ]
    ]


def derive_exposure(ex):

    ex = ex.copy()

    exposure = (
        ex
        .groupby("USUBJID")
        .agg(
            NDOSES=("EXSEQ", "count"),
            CUMDOSE=("EXDOSE", "sum"),
            AVGDOSE=("EXDOSE", "mean"),
            MAXDOSELVL=("EXDOSELVL", "max"),
        )
        .reset_index()
    )

    return exposure

def derive_disposition(ds):

    ds = ds.copy()

    ds = ds.sort_values(["USUBJID", "DSSTDTC"])

    disposition = (
        ds
        .groupby("USUBJID")
        .last()
        .reset_index()
    )

    disposition = disposition.rename(
        columns={
            "DSDECOD": "EOSSTT",
            "DSTERM": "DCREASON"
        }
    )

    return disposition[
        [
            "USUBJID",
            "EOSSTT",
            "DCREASON"
        ]
    ]







