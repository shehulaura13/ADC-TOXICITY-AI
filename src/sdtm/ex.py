from pathlib import Path

import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_EX,EXTRT,EXDOSFRQ,EXDOSU,EXROUTE
from src.sdtm.validators.ex_validator import validate_ex


def build_ex(patients):

    rows = []

    for patient in patients:

        exseq = 1

        for visit in patient.visits:


            if not visit.decision.treatment_given:
                continue

            visit_name = f"Cycle {visit.cycle}"
            visitnum = visit.cycle


            rows.append({

                "STUDYID": STUDYID,

                "DOMAIN": DOMAIN_EX,

                "USUBJID": patient.demographics.patient_id,

                "EXSEQ": exseq,

                "EXTRT": EXTRT,

                "EXDOSE": visit.exposure.dose_mg,

                "EXDOSU": EXDOSU,

                "EXROUTE": EXROUTE,

                "EXDOSFRQ": EXDOSFRQ,

                "EXSTDTC": (
                    visit.visit_date.strftime(DATE_FORMAT)
                    if visit.visit_date
                    else None
                ),

                "VISIT": visit_name,
                
                "VISITNUM": visitnum,

                # ---- useful analysis variables ----
                "EXTREAT": "Y" if visit.decision.treatment_given else "N",

                "EXDOSEKG": visit.exposure.dose_mg_per_kg,

                "EXDOSELVL": visit.decision.dose_level.name,

                "EXDELAY": "Y" if visit.decision.dose_delay else "N",

                "EXREDUCE": "Y" if visit.decision.dose_reduction else "N",

                "EXDISC": "Y" if visit.decision.discontinue else "N",

                "EXREASON": visit.decision.reason

            })

            exseq += 1

    return pd.DataFrame(rows)


def save_ex(ex):

    SDTM_DATA.mkdir(parents=True, exist_ok=True)

    output = SDTM_DATA / "ex.csv"

    ex.to_csv(output, index=False)

    print(f"Saved {len(ex):,} EX records to {output}")


def generate_ex(patients):

    ex = build_ex(patients)

    validate_ex(ex)

    save_ex(ex)

    return ex

