import logging

import pandas as pd

from src.ml.dataset.timeline import build_timeline
from src.ml.dataset.merge_adsl import merge_adsl
from src.ml.dataset.merge_adlb import merge_adlb
from src.ml.dataset.merge_adex import merge_adex
from src.ml.dataset.merge_adeg import merge_adeg
from src.ml.dataset.merge_adae import merge_adae
from src.ml.dataset.merge_rs import merge_rs
from src.ml.dataset.merge_ds import merge_ds
from src.ml.dataset.validator import validate_ml_master

from src.utils.config import (
    ADAM_DATA,
    SDTM_DATA,
    ML_DATA,
)

logger = logging.getLogger(__name__)


def build_ml_dataset():

    logger.info(
        "Loading ADaM and SDTM datasets..."
    )

    # ---------------------------------------------------------
    # ADaM
    # ---------------------------------------------------------

    adsl = pd.read_csv(
        ADAM_DATA / "adsl.csv"
    )

    adlb = pd.read_csv(
        ADAM_DATA / "adlb.csv"
    )

    adae = pd.read_csv(
        ADAM_DATA / "adae.csv"
    )

    adex = pd.read_csv(
        ADAM_DATA / "adex.csv"
    )

    adeg = pd.read_csv(
        ADAM_DATA / "adeg.csv"
    )

    # ---------------------------------------------------------
    # SDTM domains
    # ---------------------------------------------------------

    rs = pd.read_csv(
        SDTM_DATA / "rs.csv"
    )

    ds = pd.read_csv(
        SDTM_DATA / "ds.csv"
    )

    # =========================================================
    # 1. COMPLETE PATIENT × CYCLE BACKBONE
    # =========================================================

    print("Building complete timeline...")

    ml = build_timeline(
        adlb
    )

    # =========================================================
    # 2. PATIENT-LEVEL VARIABLES
    # =========================================================

    print("Merging ADSL...")

    ml = merge_adsl(
        ml,
        adsl,
    )

    # =========================================================
    # 3. LABORATORY DATA
    # =========================================================

    print("Merging ADLB...")

    ml = merge_adlb(
        ml,
        adlb,
    )

    # =========================================================
    # 4. CARDIAC / LVEF
    # =========================================================

    print("Merging ADEG...")

    ml = merge_adeg(
        ml,
        adeg,
    )

    # =========================================================
    # 5. ADMINISTERED EXPOSURE
    # =========================================================

    print("Merging ADEX...")

    ml = merge_adex(
        ml,
        adex,
    )

    # =========================================================
    # 6. RECIST
    # =========================================================

    print("Merging RS...")

    ml = merge_rs(
        ml,
        rs,
    )

    # =========================================================
    # 7. DISPOSITION
    # =========================================================

    print("Merging DS...")

    ml = merge_ds(
        ml,
        ds,
    )

    # =========================================================
    # 8. DELAY FLAG
    # =========================================================

    ml["DOSE_DELAY"] = (
        (ml["CYCLE"] > 0)
        & (ml["TREATMENT_GIVEN"] == 0)
        & (ml["DISCONTINUE"] == 0)
        & (ml["COMPLETED"] == 0)
    ).astype(int)

    # =========================================================
    # 9. TOXICITY
    # =========================================================

    print("Merging ADAE...")

    ml = merge_adae(
        ml,
        adae,
    )

    # =========================================================
    # 10. FINAL ORDER
    # =========================================================

    ml = (
        ml
        .sort_values(
            ["USUBJID", "CYCLE"]
        )
        .reset_index(drop=True)
    )

    # =========================================================
    # 11. VALIDATE
    # =========================================================

    print("Validating ML_MASTER...")

    validate_ml_master(
        ml
    )

    # =========================================================
    # 12. SAVE
    # =========================================================

    ML_DATA.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        ML_DATA / "ml_master.csv"
    )

    ml.to_csv(
        output,
        index=False,
    )

    # =========================================================
    # SUMMARY
    # =========================================================

    print()
    print(
        "========== ML MASTER SUMMARY =========="
    )

    print(
        f"Patients      : {ml['USUBJID'].nunique():,}"
    )

    print(
        f"Rows          : {len(ml):,}"
    )

    print(
        f"Columns       : {len(ml.columns):,}"
    )

    print(
        f"Delay cycles  : {ml['DOSE_DELAY'].sum():,}"
    )

    print(
        f"Discontinued  : {ml['DISCONTINUE'].sum():,}"
    )

    print(
        f"Completed     : {ml['COMPLETED'].sum():,}"
    )

    print(
        f"PD cycles     : {ml['PD_FLAG'].sum():,}"
    )

    print(
        f"ORR cycles    : {ml['ORR_FLAG'].sum():,}"
    )

    print(
        f"Saved         : {output}"
    )

    print(
        "========================================"
    )

    return ml


if __name__ == "__main__":
    build_ml_dataset()

