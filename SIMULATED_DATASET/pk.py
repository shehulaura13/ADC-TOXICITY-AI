from __future__ import annotations
from SIMULATED_DATASET.constants import (
    BASE_CLEARANCE,
    BASE_VOLUME,
    ALBUMIN_CL_WEIGHT,
    AGE_CL_WEIGHT,
    FRAILTY_CL_WEIGHT,
    LIVER_CL_WEIGHT,
    MIN_CLEARANCE,
    MAX_CLEARANCE,
    MIN_VOLUME,
    MAX_VOLUME,
    DOSE_LEVELS,
    )
from SIMULATED_DATASET.visit import Exposure


###############################################################################
# Dose
###############################################################################

def calculate_dose(patient,
                   visit,) -> float:
    """
    Kadcyla dose (mg).
    """

    
    dose_mg_per_kg = DOSE_LEVELS[
    visit.decision.dose_level
]

    dose_mg = (
    dose_mg_per_kg
    * patient.demographics.weight_kg
)

    return dose_mg, dose_mg_per_kg


###############################################################################
# Volume of Distribution
###############################################################################

def calculate_volume_distribution(
    weight_kg: float,
) -> float:
    """
    Simple body-weight scaling.
    """

    vd = BASE_VOLUME * (weight_kg / 70.0)

    vd = max(MIN_VOLUME, vd)
    vd = min(MAX_VOLUME, vd)

    return vd


###############################################################################
# Clearance
###############################################################################

def calculate_clearance(
    patient,
    visit,
) -> float:

    demographics = patient.demographics
    physiology = patient.physiology
    labs = visit.labs

    clearance = BASE_CLEARANCE

    # Albumin
    clearance *= (
        1.0
        + ALBUMIN_CL_WEIGHT
        * (labs.albumin - 4.0)
    )

    # Age
    clearance *= (
        1.0
        - AGE_CL_WEIGHT
        * max(0.0, demographics.age - 55.0)
    )

    # Tumor burden: more tumor = faster target-mediated clearance
    clearance *= (1.0 + 0.15 * patient.physiology.tumor.burden)

    # Body weight scaling: bigger people clear a bit faster
    clearance *= (demographics.weight_kg / 70.0) ** 0.75


    # Frailty
    clearance *= (
        1.0
        - FRAILTY_CL_WEIGHT
        * physiology.systemic.frailty
    )

    # Chronic liver reserve
    clearance *= (
        1.0
        - LIVER_CL_WEIGHT
        * (1.0 - physiology.liver.reserve)
    )

    # Acute liver injury


    liver_factor = (

        0.05 * max(0.0, labs.alt_uln_ratio - 1.0)

        + 0.05 * max(0.0, labs.ast_uln_ratio - 1.0)

        + 0.10 * max(0.0, labs.bilirubin_uln_ratio - 1.0)
    )


    clearance *= max(0.2, (1.0 - liver_factor))

    # Keep within physiological limits
    clearance = max(
        MIN_CLEARANCE,
        clearance,
    )

    clearance = min(
        MAX_CLEARANCE,
        clearance,
    )

    return clearance


###############################################################################
# Exposure Metrics
###############################################################################

def calculate_auc(
    dose_mg: float,
    clearance: float,
) -> float:
  

    return dose_mg / clearance


def calculate_cmax(
    dose_mg: float,
    volume_distribution: float,
) -> float:
    """
    Approximate peak concentration.
    """

    return dose_mg / volume_distribution


def calculate_average_concentration(
    auc: float,
    dosing_interval_days: float = 21.0,
) -> float:
    """
    Mean concentration over one dosing interval.
    """

    return auc / dosing_interval_days
###############################################################################
# PK Simulation
###############################################################################



def simulate_pk(
    patient,
    visit,
) -> Exposure:
   
    # -------------------------------------------------------------------------
    # Dose
    # -------------------------------------------------------------------------

    dose_mg,dose_mg_per_kg = calculate_dose(patient,
                             visit,)

    # -------------------------------------------------------------------------
    # Distribution
    # -------------------------------------------------------------------------

    volume_distribution = calculate_volume_distribution(
        patient.demographics.weight_kg
    )

    # -------------------------------------------------------------------------
    # Clearance
    # -------------------------------------------------------------------------

    clearance = calculate_clearance(
        patient,
        visit,
    )

    # -------------------------------------------------------------------------
    # Exposure
    # -------------------------------------------------------------------------

    auc = calculate_auc(
        dose_mg,
        clearance,
    )

    cmax = calculate_cmax(
        dose_mg,
        volume_distribution,
    )

    concentration = calculate_average_concentration(
        auc
    )

    # -------------------------------------------------------------------------
    # Save results
    # -------------------------------------------------------------------------

    exposure = Exposure(

        dose_mg=dose_mg,

        dose_mg_per_kg=dose_mg_per_kg,

        auc=auc,

        cmax=cmax,

        clearance=clearance,

        concentration=concentration,
    )

    visit.exposure = exposure

    return exposure


