import pandas as pd

from src.utils.config import SDTM_DATA, DATE_FORMAT,STUDYID,DOMAIN_VS
from src.sdtm.validators.vs_validator import validate_vs



VS_METADATA = {

    "height_cm": {
        "VSTESTCD": "HEIGHT",
        "VSTEST": "Height",
        "UNIT": "cm"
    },

    "weight_kg": {
        "VSTESTCD": "WEIGHT",
        "VSTEST": "Weight",
        "UNIT": "kg"
    },

    "bmi": {
        "VSTESTCD": "BMI",
        "VSTEST": "Body Mass Index",
        "UNIT": "kg/m2"
    },

    "bsa": {
        "VSTESTCD": "BSA",
        "VSTEST": "Body Surface Area",
        "UNIT": "m2"
    }

}


def build_vs(patients):

    rows = []

    for patient in patients:

        vsseq = 1

        demo = patient.demographics

        baseline = patient.visits[0]

        for variable, meta in VS_METADATA.items():

            value = getattr(demo, variable)

            rows.append({

                "STUDYID": STUDYID,

                "DOMAIN": DOMAIN_VS,

                "USUBJID": demo.patient_id,

                "VSSEQ": vsseq,

                "VSTESTCD": meta["VSTESTCD"],
                "VSTEST": meta["VSTEST"],

                "VSORRES": value,
                "VSORRESU": meta["UNIT"],

                "VSSTRESN": value,
                "VSSTRESU": meta["UNIT"],

                "VSDTC": baseline.visit_date.strftime(DATE_FORMAT),

                "VISIT": "Baseline",
                
                "VISITNUM": 0

            })

            vsseq += 1

    return pd.DataFrame(rows)


def save_vs(vs):

    output = SDTM_DATA / "vs.csv"

    vs.to_csv(output, index=False)

    print(f"Saved {len(vs):,} VS records")


def generate_vs(patients):

    vs = build_vs(patients)

    validate_vs(vs)

    save_vs(vs)

    return vs

