import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_EG
from src.sdtm.validators.eg_validator import validate_eg




def build_eg(patients):

    rows = []

    for patient in patients:

        egseq = 1

        for visit in patient.visits:

            if visit.labs is None:
                continue

            rows.append({

                "STUDYID": STUDYID,
                
                "DOMAIN": DOMAIN_EG,

                "USUBJID": patient.demographics.patient_id,

                "EGSEQ": egseq,

                "EGTESTCD": "LVEF",

                "EGTEST": "Left Ventricular Ejection Fraction",

                "EGORRES": visit.labs.lvef,

                "EGORRESU": "%",

                "EGSTRESN": visit.labs.lvef,

                "EGSTRESU": "%",

                "EGDTC": visit.visit_date.strftime(DATE_FORMAT),

                "VISIT":
                    "Baseline"
                    if visit.visit_type.name == "BASELINE"
                    else f"Cycle {visit.cycle}",

                "VISITNUM":
                    0
                    if visit.visit_type.name == "BASELINE"
                    else visit.cycle

            })

            egseq += 1

    return pd.DataFrame(rows)


def save_eg(eg):

    output = SDTM_DATA / "eg.csv"

    eg.to_csv(output, index=False)

    print(f"Saved {len(eg):,} EG records")


def generate_eg(patients):

    eg = build_eg(patients)

    validate_eg(eg)

    save_eg(eg)

    return eg

