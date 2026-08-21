"""
SDTM DM Builder

Purpose
-------
Create the SDTM Demographics (DM) domain.

Input
-----
List[Patient]

Output
------
pandas.DataFrame

One row
-------
One patient.

Traceability
------------
Patient.demographics -> DM
"""

from __future__ import annotations

import pandas as pd

from SIMULATED_DATASET.patient import Patient
from src.sdtm.validators.dm_validator import validate_dm
from src.utils.config import SDTM_DATA

from src.utils.config import (
    STUDYID,
    SITEID,
    ARM,
    ARMCD,
    DOMAIN_DM,
    DATE_FORMAT,
)


def build_dm(patients: list[Patient]) -> pd.DataFrame:

    records = []

    for patient in patients:

        first_visit = patient.visits[0] if patient.visits else None
        last_visit = patient.visits[-1] if patient.visits else None

        record = {

            "STUDYID": STUDYID,

            "DOMAIN": DOMAIN_DM,

            "USUBJID": patient.demographics.patient_id,

            "SUBJID": patient.demographics.patient_id.split("-")[-1],

            "SITEID": SITEID,

            "ARMCD": ARMCD,

            "ARM": ARM,

            "ACTARMCD": ARMCD,

            "ACTARM": ARM,

            "AGE": patient.demographics.age,

            "AGEU": "YEARS",

            "SEX": {"MALE": "M",
                    "FEMALE": "F"
                    }.get(patient.demographics.sex.upper(), "U")
,

            "RACE": patient.demographics.race.name,

            "RFSTDTC":
                first_visit.visit_date.strftime(DATE_FORMAT)
                if first_visit and first_visit.visit_date
                else None,

            "RFENDTC":
                last_visit.visit_date.strftime(DATE_FORMAT)
                if last_visit and last_visit.visit_date
                else None,

        }

        records.append(record)

    return pd.DataFrame(records)

def save_dm(dm):

    

    output = SDTM_DATA / "dm.csv"

    dm.to_csv(output, index=False)

    print(f"Saved {len(dm):,} DM records to {output}")


def generate_dm(patients):

    dm = build_dm(patients)
    validate_dm(dm)
    save_dm(dm)

   

    return dm

