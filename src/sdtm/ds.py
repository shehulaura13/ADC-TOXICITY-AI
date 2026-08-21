import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_DS
from src.sdtm.validators.ds_validator import validate_ds




def build_ds(patients):

    rows = []

    for patient in patients:

        dsseq = 1

        for visit in patient.visits:

            decision = visit.decision

            if visit.visit_type.name == "BASELINE":
                continue

            if decision.discontinue:

                reason = decision.reason or "Treatment Discontinued"

                reason_upper = reason.upper()

                if "PROGRESS" in reason_upper:
                    dsdecod = "PROGRESSIVE DISEASE"

                elif "TOX" in reason_upper or "ADVERSE" in reason_upper:
                    dsdecod = "ADVERSE EVENT"

                else:
                    dsdecod = "TREATMENT DISCONTINUED"

                rows.append({

                    "STUDYID": STUDYID,
                    "DOMAIN": DOMAIN_DS,

                    "USUBJID": patient.demographics.patient_id,

                    "DSSEQ": dsseq,

                    "DSTERM": reason,

                    "DSDECOD": dsdecod,

                    "DSCAT": "DISPOSITION EVENT",

                    "DSSTDTC": (
                        visit.visit_date.strftime(DATE_FORMAT)
                        if visit.visit_date
                        else None
                    ),

                    "VISIT": f"Cycle {visit.cycle}",
                    "VISITNUM": visit.cycle

                })

                dsseq += 1

        # Subject completed treatment without discontinuation
        if not any(v.decision.discontinue for v in patient.visits):

            last_visit = patient.visits[-1]

            rows.append({

                "STUDYID": STUDYID,
                
                "DOMAIN": DOMAIN_DS,

                "USUBJID": patient.demographics.patient_id,

                "DSSEQ": dsseq,

                "DSTERM": "Completed Treatment",

                "DSDECOD": "COMPLETED",

                "DSCAT": "DISPOSITION EVENT",

                "DSSTDTC": (
                    last_visit.visit_date.strftime(DATE_FORMAT)
                    if last_visit.visit_date
                    else None
                ),

                "VISIT": f"Cycle {last_visit.cycle}",
                "VISITNUM": last_visit.cycle

            })

    return pd.DataFrame(rows)


def save_ds(ds):

    SDTM_DATA.mkdir(parents=True, exist_ok=True)

    output = SDTM_DATA / "ds.csv"

    ds.to_csv(output, index=False)

    print(f"Saved {len(ds):,} DS records to {output}")


def generate_ds(patients):

    ds = build_ds(patients)

    validate_ds(ds)

    save_ds(ds)

    return ds

