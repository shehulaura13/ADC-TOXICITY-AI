import pandas as pd

from src.utils.config import SDTM_DATA,STUDYID,DOMAIN_MH
from src.sdtm.validators.mh_validator import validate_mh




def build_mh(patients):

    rows = []

    for patient in patients:

        disease = patient.disease
        mhseq = 1

        def add_record(term, category, value):

            nonlocal mhseq

            rows.append({

                "STUDYID": STUDYID,
                
                "DOMAIN": DOMAIN_MH,

                "USUBJID": patient.demographics.patient_id,

                "MHSEQ": mhseq,

                "MHTERM": term,

                "MHCAT": category,

                "MHVAL": value

            })

            mhseq += 1

        # ECOG
        add_record(
            "ECOG Performance Status",
            "BASELINE",
            disease.ecog.name
        )

        # Prior therapy lines
        add_record(
            "Prior Therapy Lines",
            "ONCOLOGY HISTORY",
            disease.prior_therapy_lines
        )

        # Prior anthracycline
        if disease.prior_anthracycline:
            add_record(
                "Prior Anthracycline",
                "TREATMENT HISTORY",
                "YES"
            )

        # Metastases
        if disease.liver_metastases:
            add_record(
                "Liver Metastases",
                "DISEASE HISTORY",
                "YES"
            )

        if disease.lung_metastases:
            add_record(
                "Lung Metastases",
                "DISEASE HISTORY",
                "YES"
            )

        if disease.bone_metastases:
            add_record(
                "Bone Metastases",
                "DISEASE HISTORY",
                "YES"
            )

        if disease.brain_metastases:
            add_record(
                "Brain Metastases",
                "DISEASE HISTORY",
                "YES"
            )

    return pd.DataFrame(rows)


def save_mh(mh):

    SDTM_DATA.mkdir(parents=True, exist_ok=True)

    output = SDTM_DATA / "mh.csv"

    mh.to_csv(output, index=False)

    print(f"Saved {len(mh):,} MH records to {output}")


def generate_mh(patients):

    mh = build_mh(patients)

    validate_mh(mh)

    save_mh(mh)

    return mh

