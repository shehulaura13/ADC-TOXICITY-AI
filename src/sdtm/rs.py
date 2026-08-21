import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_RS
from src.sdtm.validators.rs_validator import validate_rs



def build_rs(patients):

    rows = []

    for patient in patients:

        rsseq = 1

        for visit in patient.visits:

            if visit.tumor is None:
                continue

            rows.append({

                "STUDYID": STUDYID,
                
                "DOMAIN": DOMAIN_RS,

                "USUBJID": patient.demographics.patient_id,

                "RSSEQ": rsseq,

                "RSTESTCD": "RECIST",

                "RSTEST": "RECIST Overall Response",

                "RSORRES": visit.tumor.response.name,

                "RSSTRESC": visit.tumor.response.name,

                "RSEVAL": "INVESTIGATOR",

                "RSDTC": visit.visit_date.strftime(DATE_FORMAT),

                "VISIT":
                    "Baseline"
                    if visit.visit_type.name == "BASELINE"
                    else f"Cycle {visit.cycle}",

                "VISITNUM":
                    0
                    if visit.visit_type.name == "BASELINE"
                    else visit.cycle,

                "PCT_CHANGE": visit.tumor.percent_change

            })

            rsseq += 1

    return pd.DataFrame(rows)


def save_rs(rs):

    output = SDTM_DATA / "rs.csv"

    rs.to_csv(output, index=False)

    print(f"Saved {len(rs):,} RS records")


def generate_rs(patients):

    rs = build_rs(patients)

    validate_rs(rs)

    save_rs(rs)

    return rs

