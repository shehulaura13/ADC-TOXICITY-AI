from pathlib import Path

import pandas as pd

from src.utils.config import SDTM_DATA
from src.sdtm.validators.lb_validator import validate_lb
from src.utils.config import DATE_FORMAT,STUDYID,STUDY_NAME,DOMAIN_LB


# ---------------------------------------
# SDTM Laboratory Metadata
# ---------------------------------------

LAB_METADATA = {
    "platelets": {
        "LBTESTCD": "PLAT",
        "LBTEST": "Platelet Count",
        "UNIT": "10^9/L",
    },
    "anc": {
        "LBTESTCD": "ANC",
        "LBTEST": "Absolute Neutrophil Count",
        "UNIT": "10^9/L",
    },
    "hemoglobin": {
        "LBTESTCD": "HGB",
        "LBTEST": "Hemoglobin",
        "UNIT": "g/dL",
    },
    "alt": {
        "LBTESTCD": "ALT",
        "LBTEST": "Alanine Aminotransferase",
        "UNIT": "U/L",
    },
    "ast": {
        "LBTESTCD": "AST",
        "LBTEST": "Aspartate Aminotransferase",
        "UNIT": "U/L",
    },
    "alp": {
        "LBTESTCD": "ALP",
        "LBTEST": "Alkaline Phosphatase",
        "UNIT": "U/L",
    },
    "bilirubin": {
        "LBTESTCD": "BILI",
        "LBTEST": "Bilirubin",
        "UNIT": "mg/dL",
    },
    "albumin": {
        "LBTESTCD": "ALB",
        "LBTEST": "Albumin",
        "UNIT": "g/dL",
    },
}

def build_lb(patients):

    rows = []
    

    for patient in patients:

        lbseq = 1

        for visit in patient.visits:

            if visit.visit_type.name == "BASELINE":

                  visit_name = "Baseline"

                  visitnum = 0

            else:

                  visit_name = f"Cycle {visit.cycle}"

                  visitnum = visit.cycle

        


            for lab_name, meta in LAB_METADATA.items():

                if visit.labs is None:
                     continue

                value = getattr(visit.labs, lab_name, None)

                rows.append({

                    "STUDYID": STUDYID,
                    
                    "DOMAIN": DOMAIN_LB,

                    "USUBJID": patient.demographics.patient_id,

                    "LBSEQ": lbseq,

                    "VISIT": visit_name,
                    "VISITNUM": visitnum,

                    "LBDTC": (visit.visit_date.strftime(DATE_FORMAT)
                              if visit.visit_date 
                              else None),

                    "LBTESTCD": meta["LBTESTCD"],
                    "LBTEST": meta["LBTEST"],

                    "LBORRES": value,
                    "LBORRESU": meta["UNIT"],

                    "LBSTRESN": value,
                    "LBSTRESU": meta["UNIT"]

                })

                lbseq += 1

    return pd.DataFrame(rows)


def save_lb(lb):

    output = SDTM_DATA / "lb.csv"

    lb.to_csv(output, index=False)

    print(f"Saved {len(lb):,} LB records to {output}")


def generate_lb(patients):

    lb = build_lb(patients)

    validate_lb(lb)

    save_lb(lb)

    return lb


