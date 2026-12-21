from __future__ import annotations
import math
import random
from SIMULATED_DATASET.constants import *
from SIMULATED_DATASET.patient import (
    BoneMarrowState,
    LiverState,
    HeartState,
    TumorState,
    SystemicState,
    Physiology,
    Demographics,
    Disease,
)

###############################################################################
# Generic utilities
###############################################################################

def clip(value: float,
         minimum: float,
         maximum: float) -> float:
    """
    Restrict value to an interval.
    """
    return max(minimum, min(maximum, value))


def truncated_normal(
    mean: float,
    sd: float,
    minimum: float,
    maximum: float,
) -> float:
    """
    Sample from a truncated Gaussian distribution.
    """

    while True:

        x = random.gauss(mean, sd)

        if minimum <= x <= maximum:
            return x




###############################################################################
# Anthropometry
###############################################################################

def calculate_bmi(
    height_cm: float,
    weight_kg: float,
) -> float:

    height_m = height_cm / 100.0

    return weight_kg / (height_m ** 2)


def calculate_bsa(
    height_cm: float,
    weight_kg: float,
) -> float:
    

    return math.sqrt(
        (height_cm * weight_kg) / 3600.0
    )


###############################################################################
# Biological modifiers
###############################################################################

def age_modifier(age: int) -> float:
    """
    Biological reserve decreases gradually with age.
    """

    modifier = 1.0 - ((age - 18) / 120.0)

    return clip(
        modifier,
        0.45,
        1.00,
    )


def albumin_modifier(albumin: float) -> float:
    """
    Albumin is a surrogate for physiologic reserve.
    """

    return clip(
        albumin / ALBUMIN_LLN,
        0.60,
        1.20,
    )


def ecog_modifier(ecog: int) -> float:
    """
    ECOG performance status modifier.
    """

    return clip(
        1.0 - (ecog * 0.20),
        0.20,
        1.00,
    )


###############################################################################
# Random biological variability
###############################################################################

def biological_noise(
    sd: float = 0.03,
) -> float:
    """
    Small inter-patient variability.
    """

    return random.gauss(
        0.0,
        sd,
    )


###############################################################################
# Validation helpers
###############################################################################

def validate_probability(value: float) -> float:

    return clip(
        value,
        0.0,
        1.0,
    )


def validate_reserve(value: float) -> float:

    return clip(
        value,
        MIN_RESERVE,
        MAX_RESERVE,
    )


###############################################################################
# Hidden Systemic Physiology
###############################################################################

def create_systemic_state(
    demographics: Demographics,
    disease: Disease,
    baseline_albumin: float,
) -> SystemicState:
  
    # ----------------------------------------------------------
    # Frailty
    # ----------------------------------------------------------

    frailty = BASELINE_FRAILTY

    # Older patients have lower physiologic reserve
    frailty += (1.0 - age_modifier(demographics.age)) * 0.30

    # Low albumin reflects frailty / malnutrition
    frailty += (1.0 - albumin_modifier(baseline_albumin)) * 0.25

    # ECOG contributes independently
    frailty += (1.0 - ecog_modifier(disease.ecog.value)) * 0.20

    # Small biological variability
    frailty += biological_noise()

    frailty = clip(
        frailty,
        MIN_FRAILTY,
        MAX_FRAILTY,
    )

    # ----------------------------------------------------------
    # Recovery Capacity
    # ----------------------------------------------------------

    recovery = (
        BASELINE_RECOVERY
        - 0.40 * frailty
        + biological_noise(0.02)
    )

    recovery = clip(
        recovery,
        MIN_RECOVERY,
        MAX_RECOVERY,
    )

    # ----------------------------------------------------------
    # Systemic Inflammation
    # ----------------------------------------------------------

    metastatic_sites = sum(
        (
            disease.liver_metastases,
            disease.lung_metastases,
            disease.bone_metastases,
            disease.brain_metastases,
        )
    )

    inflammation = (
        0.20
        + metastatic_sites * 0.08
        + frailty * 0.20
        + biological_noise(0.02)
    )

    inflammation = clip(
        inflammation,
        0.0,
        1.0,
    )

    # ----------------------------------------------------------
    # Build object
    # ----------------------------------------------------------

    systemic = SystemicState(
        frailty=frailty,
        recovery_capacity=recovery,
        inflammation=inflammation,
    )

    systemic.validate()

    return systemic
###############################################################################
# Hidden Bone Marrow Physiology
###############################################################################

def create_bone_marrow_state(
    demographics: Demographics,
    disease: Disease,
    systemic: SystemicState,
    baseline_anc: float,
    baseline_platelets: float,
) -> BoneMarrowState:
   

    # ----------------------------------------------------------
    # Bone marrow reserve
    # ----------------------------------------------------------

    reserve = BASELINE_RESERVE

    # Physiologic aging
    reserve *= age_modifier(
        demographics.age
    )

    # Frailty reduces reserve
    reserve -= systemic.frailty * 0.15

    # Prior chemotherapy damages marrow reserve
    if disease.prior_anthracycline:
        reserve -= 0.10

    # Low baseline ANC indicates limited reserve
    if baseline_anc < 2.0:
        reserve -= 0.08

    # Low platelet count suggests impaired hematopoiesis
    if baseline_platelets < 180:
        reserve -= 0.06

    # Normal biological variability
    reserve += biological_noise()

    reserve = validate_reserve(
        reserve
    )

    # ----------------------------------------------------------
    # Regeneration capacity
    # ----------------------------------------------------------

    regeneration = (
        0.85
        - systemic.frailty * 0.25
        + biological_noise(0.02)
    )

    regeneration = validate_probability(
        regeneration
    )
    sensitivity = (
    1.0
    + biological_noise(0.15)
)

    sensitivity = max(
    0.6,
    min(1.4, sensitivity),
)

    # ----------------------------------------------------------
    # Create marrow object
    # ----------------------------------------------------------

    marrow = BoneMarrowState(
        reserve=reserve,
        regeneration_rate=regeneration,
        sensitivity= sensitivity,
        baseline_platelets= baseline_platelets,
        baseline_anc= baseline_anc,
        cumulative_damage=0.0,
    )

    marrow.validate()

    return marrow
###############################################################################
# Hidden Liver Physiology
###############################################################################

def create_liver_state(
    demographics: Demographics,
    disease: Disease,
    systemic: SystemicState,
    baseline_alt: float,
    baseline_ast: float,
) -> LiverState:
  
    # ----------------------------------------------------------
    # Hepatic reserve
    # ----------------------------------------------------------

    reserve = BASELINE_RESERVE

    # Physiologic aging
    reserve *= age_modifier(
        demographics.age
    )

    # Frailty decreases reserve
    reserve -= systemic.frailty * 0.10

    # Liver metastases reduce functional reserve
    if disease.liver_metastases:
        reserve -= 0.15

    # Mild baseline transaminitis indicates reduced reserve
    if baseline_alt > 35.0:
        reserve -= 0.05

    if baseline_ast > 35.0:
        reserve -= 0.05

    # Normal biological variability
    reserve += biological_noise()

    reserve = validate_reserve(
        reserve
    )

    # ----------------------------------------------------------
    # Regeneration capacity
    # ----------------------------------------------------------

    regeneration = (
        0.82
        - systemic.frailty * 0.18
        + biological_noise(0.02)
    )

    regeneration = validate_probability(
        regeneration
    )

    # ----------------------------------------------------------
    # Create liver object
    # ----------------------------------------------------------

    liver = LiverState(
        reserve=reserve,
        regeneration_rate=regeneration,
        baseline_alt=baseline_alt,
        baseline_ast=baseline_ast,
        sensitivity=float(LIVER_SENSITIVITY + biological_noise(0.08),),
        cumulative_injury=0.0,
        
        )

    liver.validate()

    return liver
###############################################################################
# Hidden Cardiac Physiology
###############################################################################
regeneration_rate = 0.02

def create_heart_state(
    demographics: Demographics,
    disease: Disease,
    systemic: SystemicState,
) -> HeartState:
   

    reserve = BASELINE_RESERVE

    # Physiologic aging
    reserve *= age_modifier(
        demographics.age
    )

    # Frailty decreases cardiac reserve
    reserve -= systemic.frailty * HEART_FRAILTY_WEIGHT

    # Prior anthracyclines predispose to cardiotoxicity
    if disease.prior_anthracycline:
        reserve -= HEART_ANTHRACYCLINE_PENALTY

    reserve += biological_noise()

    reserve = validate_reserve(reserve)

    heart = HeartState(
        reserve=reserve,
        regeneration_rate=regeneration_rate,
        sensitivity=clip(1.0 + biological_noise(0.05),MIN_SENSITIVITY,MAX_SENSITIVITY),
        cumulative_damage=0.0,
    )

    heart.validate()

    return heart
###############################################################################
# Hidden Tumor Biology
###############################################################################

def create_tumor_state(
    disease: Disease,
) -> TumorState:
    
    growth_rate = clip(TUMOR_GROWTH_RATE + biological_noise(0.005),0.005,0.040)

    metastatic_sites = sum(
        (
            disease.liver_metastases,
            disease.lung_metastases,
            disease.bone_metastases,
            disease.brain_metastases,
        )
    )

    burden = (
        BASE_TUMOR_BURDEN
        + metastatic_sites * TUMOR_SITE_WEIGHT
        + biological_noise(0.04)
    )

    burden = clip(
        burden,
        MIN_TUMOR_BURDEN,
        MAX_TUMOR_BURDEN,
    )

    sensitivity = (
        BASE_TUMOR_SENSITIVITY
        - disease.prior_therapy_lines * THERAPY_SENSITIVITY_PENALTY
        + biological_noise(0.03)
    )

    sensitivity = clip(
        sensitivity,
        TUMOR_MIN_SENSITIVITY,
        MAX_SENSITIVITY,
    )

    resistance = (
        BASE_TUMOR_RESISTANCE
        + disease.prior_therapy_lines * THERAPY_RESISTANCE_WEIGHT
        + metastatic_sites * METASTATIC_RESISTANCE_WEIGHT
        + biological_noise(0.03)
    )

    resistance = clip(
        resistance,
        MIN_RESISTANCE,
        TUMOR_MAX_RESISTENCE,
    )

    tumor = TumorState(
        burden=burden,
        baseline_burden=burden,
        nadir_burden=burden,
        sensitivity=sensitivity,
        growth_rate= growth_rate,
        resistance=resistance,
    )

    tumor.validate()

    return tumor
###############################################################################
# Complete Hidden Physiology
###############################################################################

def create_physiology(
    demographics: Demographics,
    disease: Disease,
    baseline_albumin: float,
    baseline_anc: float,
    baseline_platelets: float,
    baseline_alt: float,
    baseline_ast: float,
) -> Physiology:
    """
    Create the complete hidden physiology for a newly generated patient.
    """

    systemic = create_systemic_state(
        demographics=demographics,
        disease=disease,
        baseline_albumin=baseline_albumin,
    )

    marrow = create_bone_marrow_state(
        demographics=demographics,
        disease=disease,
        systemic=systemic,
        baseline_anc=baseline_anc,
        baseline_platelets=baseline_platelets,
    )

    liver = create_liver_state(
        demographics=demographics,
        disease=disease,
        systemic=systemic,
        baseline_alt=baseline_alt,
        baseline_ast=baseline_ast,
    )

    heart = create_heart_state(
        demographics=demographics,
        disease=disease,
        systemic=systemic,
    )

    tumor = create_tumor_state(
        disease=disease,
    )

    physiology = Physiology(
        marrow=marrow,
        liver=liver,
        heart=heart,
        tumor=tumor,
        systemic=systemic,
    )

    physiology.validate()

    return physiology


