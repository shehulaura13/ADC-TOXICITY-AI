import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_AE
from src.sdtm.validators.ae_validator import validate_ae





AE_METADATA = {

    "neutropenia": {
        "AETERM": "Neutropenia",
        "AEDECOD": "NEUTROPENIA",
    },

    "thrombocytopenia": {
        "AETERM": "Thrombocytopenia",
        "AEDECOD": "THROMBOCYTOPENIA",
    },

    "hepatotoxicity": {
        "AETERM": "Hepatotoxicity",
        "AEDECOD": "HEPATOTOXICITY",
    },

    "cardiotoxicity": {
        "AETERM": "Cardiotoxicity",
        "AEDECOD": "CARDIOTOXICITY",
    },

}


def build_ae(patients):

    rows = []

    for patient in patients:

        aeseq = 1

        for visit in patient.visits:

            if visit.visit_type.name == "BASELINE":
                continue

            tox = visit.toxicity

            if tox is None:
                continue

            visit_name = f"Cycle {visit.cycle}"
            visitnum = visit.cycle

            for tox_name, meta in AE_METADATA.items():

                grade = getattr(tox, tox_name)

                if grade <= 0:
                    continue

                if grade == 1:
                    severity = "MILD"
                elif grade == 2:
                    severity = "MODERATE"
                else:
                    severity = "SEVERE"

                rows.append({

                    "STUDYID": STUDYID,
                    "DOMAIN": DOMAIN_AE,

                    "USUBJID": patient.demographics.patient_id,

                    "AESEQ": aeseq,

                    "AETERM": meta["AETERM"],
                    "AEDECOD": meta["AEDECOD"],

                    "AESEV": severity,

                    "AETOXGR": grade,

                    "AESTDTC": (
                        visit.visit_date.strftime(DATE_FORMAT)
                        if visit.visit_date
                        else None
                    ),

                    "VISIT": visit_name,
                    "VISITNUM": visitnum,

                })

                aeseq += 1

    return pd.DataFrame(rows)

def save_ae(ae):

    SDTM_DATA.mkdir(parents=True, exist_ok=True)

    output = SDTM_DATA / "ae.csv"

    ae.to_csv(output, index=False)

    print(f"Saved {len(ae):,} AE records to {output}")
def generate_ae(patients):

    ae = build_ae(patients)

    validate_ae(ae)

    save_ae(ae)

    return ae



