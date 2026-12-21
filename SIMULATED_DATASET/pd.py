from __future__ import annotations
from SIMULATED_DATASET.enums import (
    CTCAEGrade,
    RECISTResponse,
    )
from SIMULATED_DATASET.constants import *
from numpy import clip
import numpy as np

###############################################################################
# HELPER: Time course of toxicity
###############################################################################

def time_factor(day, peak_day, width=4.0):
    """Gaussian. peak=1.0 at peak_day. Used for nadir timing"""
    return np.exp(-((day - peak_day)**2) / (2*width**2))

def get_cycle_fatigue(patient, cycle):
    """Marrow gets tired. Regen drops 5% per cycle."""
    fatigue = 0.95 ** max(0, cycle - 1)
    return max(0.6, fatigue) # don't go below 60% regen

###############################################################################
# Platelets - DAILY UPDATE
###############################################################################

def update_platelets_daily(patient, visit, day):
    marrow = patient.physiology.marrow
    dt = 1.0 # 1 day step

    effective_auc = (visit.exposure.auc / 300.0) if visit.decision.treatment_given else 0.0
    effective_cmax = visit.exposure.cmax if visit.decision.treatment_given else 0.0

    # 1. TOX PEAKS DAY 8
    tox_mult = time_factor(day, 8.0) if visit.decision.treatment_given else 0.0
    toxicity = (effective_auc * PLATELET_SENSITIVITY * marrow.sensitivity + effective_cmax * 0.02) * tox_mult

    # 2. RECOVERY DEPENDS ON DELAY. dt=1 day, but regen scaled by cycle fatigue
    fatigue = get_cycle_fatigue(patient, visit.cycle)
    recovery = (marrow.baseline_platelets - visit.labs.platelets) * 0.04 * marrow.regeneration_rate * fatigue * patient.physiology.systemic.recovery_capacity

    reserve_modifier = 1.3 - 0.3 * marrow.reserve
    platelet_change = (-toxicity * reserve_modifier * 25 + recovery * 15) / 21.0 # spread over 21 days

    visit.labs.platelets = max(MIN_PLATELETS, visit.labs.platelets + platelet_change)

    # Update reserve and cumulative damage daily
    marrow.cumulative_damage += toxicity * 0.005 / 21.0
    marrow.cumulative_damage = clip(marrow.cumulative_damage - recovery * 0.003 / 21.0, 0.0, 1.0)

    marrow.reserve = clip(marrow.reserve - toxicity * 0.001 / 21.0 + marrow.regeneration_rate * fatigue * 0.0005 / 21.0, 0.10, 1.0)

###############################################################################
# ANC - DAILY UPDATE 
###############################################################################

def update_anc_daily(patient, visit, day):
    marrow = patient.physiology.marrow
    effective_auc = (visit.exposure.auc / 300.0) if visit.decision.treatment_given else 0.0
    effective_cmax = visit.exposure.cmax if visit.decision.treatment_given else 0.0

    # 1. TOX PEAKS DAY 12
    tox_mult = time_factor(day, 12.0) if visit.decision.treatment_given else 0.0
    toxicity = (effective_auc * ANC_SENSITIVITY * marrow.sensitivity + effective_cmax * 0.01) * tox_mult

    fatigue = get_cycle_fatigue(patient, visit.cycle)
    recovery = (marrow.baseline_anc - visit.labs.anc) * RECOVERY_FACTOR * marrow.regeneration_rate * fatigue * patient.physiology.systemic.recovery_capacity
    recovery *= (1.0 - 0.40 * marrow.cumulative_damage)
    recovery = max(0.0, recovery)

    reserve_modifier = 1.3 - 0.3 * marrow.reserve
    anc_change = (-toxicity * reserve_modifier * 0.55 + recovery) / 21.0

    visit.labs.anc = max(MIN_ANC, visit.labs.anc + anc_change)

    marrow.cumulative_damage += toxicity * 0.005 / 21.0
    marrow.cumulative_damage = max(0.0, marrow.cumulative_damage - recovery * 0.02 / 21.0)

    reserve_loss = toxicity * (1.0 + marrow.cumulative_damage) * 0.0006 / 21.0
    reserve_gain = marrow.regeneration_rate * fatigue * patient.physiology.systemic.recovery_capacity * 0.0004 / 21.0
    marrow.reserve = clip(marrow.reserve - reserve_loss + reserve_gain, 0.25, 1.0)

###############################################################################
# Liver - DAILY UPDATE
###############################################################################
def update_liver_daily(patient, visit, day):
    liver = patient.physiology.liver
    labs = visit.labs
    effective_auc = (visit.exposure.auc / 300.0) if visit.decision.treatment_given else 0.0
    tox_mult = time_factor(day, 4.0) if visit.decision.treatment_given else 0.0
    reserve_modifier = 1.40 - 0.40 * liver.reserve
    injury = effective_auc * liver.sensitivity * reserve_modifier * tox_mult

    # APPLY CUMULATIVE ONLY ON PEAK DAY
    if day == 4 and visit.decision.treatment_given: # Peak day 4
        liver.cumulative_injury += injury * 0.08  # 0.08 calibrated

    liver.cumulative_injury -= liver.regeneration_rate * 0.01
    liver.cumulative_injury = clip(liver.cumulative_injury, 0.0, 1.5)

    # ALT: Daily leak from cumulative injury
    labs.alt += 60.0 * liver.cumulative_injury # This runs every day
    labs.alt -= (labs.alt - liver.baseline_alt) * LIVER_RECOVERY_RATE * liver.regeneration_rate
    labs.alt = clip(labs.alt, liver.baseline_alt, MAX_ALT)

    # AST same
    labs.ast += 40.0 * liver.cumulative_injury
    labs.ast -= (labs.ast - liver.baseline_ast) * LIVER_RECOVERY_RATE * liver.regeneration_rate
    labs.ast = clip(labs.ast, liver.baseline_ast, MAX_AST)

    # Albumin/Bili
    labs.albumin -= liver.cumulative_injury * 0.02
    labs.albumin += 0.01 * liver.regeneration_rate
    labs.albumin = clip(labs.albumin, 2.0, 5.5)

    if liver.cumulative_injury > 0.35:
        labs.bilirubin += liver.cumulative_injury * 0.015
    else:
        labs.bilirubin -= 0.02 * liver.regeneration_rate
    labs.bilirubin = clip(labs.bilirubin, 0.2, 10.0)



###############################################################################
# Heart, Tumor, Physiology - KEEP SAME, but call once per cycle
###############################################################################

def update_heart(patient, visit):
    
    exposure = visit.exposure
    heart = patient.physiology.heart
    effective_auc = (visit.exposure.auc / 300.0) if visit.decision.treatment_given else 0.0
    reserve_modifier = 1.3 - 0.3 * heart.reserve
    injury = effective_auc * heart.sensitivity * reserve_modifier
    heart.cumulative_damage += injury * 0.005
    heart.cumulative_damage = max(0.0, heart.cumulative_damage - heart.regeneration_rate * 0.001)
    effective_injury = injury + heart.cumulative_damage
    recovery = heart.regeneration_rate * CARDIAC_RECOVERY_RATE
    lvef_change = -effective_injury * LVEF_SENSITIVITY + recovery
    visit.labs.lvef = clip(visit.labs.lvef + lvef_change, MIN_ELIGIBLE_LVEF, MAX_LVEF)
    heart.reserve = max(0.10, heart.reserve - injury * 0.001)

def update_tumor(patient, visit):
    exposure = visit.exposure
    tumor = patient.physiology.tumor
    effective_auc = (
        exposure.auc / 300.0
        if visit.decision.treatment_given
        else 0.0
    )

    resistance_effect = max(
        0.0,
        1.0 - tumor.resistance
    )

    kill_fraction = (
        effective_auc
        * tumor.sensitivity
        * TUMOR_KILL_RATE
        * resistance_effect
    )

    # Safety bound:
    # never remove more than 95% of tumor in one cycle
    kill_fraction = min(
        0.95,
        max(0.0, kill_fraction)
    )

    drug_effect = (
        kill_fraction
        * tumor.burden
    )

    growth = (
        tumor.growth_rate
        * 3.0
        * tumor.burden
    )

    tumor_change = (
        growth
        - drug_effect
    )

    tumor.burden = max(
        0.0,
        min(
            MAX_TUMOR_BURDEN,
            tumor.burden + tumor_change
        )
    )


    tumor.nadir_burden = min(
        tumor.nadir_burden,
        tumor.burden
    )

    if visit.cycle > TUMOR_RESISTANCE_LAG_CYCLES:
       tumor.resistance = min(
        TUMOR_MAX_RESISTENCE,
        tumor.resistance
        + TUMOR_RESISTANCE_INCREASE_PER_CYCLE
    )




def update_physiology(patient):
    marrow = patient.physiology.marrow
    liver = patient.physiology.liver
    heart = patient.physiology.heart
    marrow.regeneration_rate = max(0.05, marrow.regeneration_rate - marrow.cumulative_damage * 0.001)
    liver.regeneration_rate = max(0.05, liver.regeneration_rate - liver.cumulative_injury * 0.001)
    heart.regeneration_rate = max(0.05, heart.regeneration_rate - heart.cumulative_damage * 0.001)

###############################################################################
# Grading + Main Loop
###############################################################################

def grade_platelets(platelets: float) -> CTCAEGrade:
    if platelets < PLATELET_G3: return CTCAEGrade.GRADE4
    elif platelets < PLATELET_G2: return CTCAEGrade.GRADE3
    elif platelets < PLATELET_G1: return CTCAEGrade.GRADE2
    return CTCAEGrade.GRADE0

def grade_anc(anc: float) -> CTCAEGrade:
    if anc < ANC_G3: return CTCAEGrade.GRADE4
    elif anc < ANC_G2: return CTCAEGrade.GRADE3
    elif anc < ANC_G1: return CTCAEGrade.GRADE2
    return CTCAEGrade.GRADE0

def grade_alt(visit) -> CTCAEGrade:
    ratio = visit.labs.alt_uln_ratio
    if ratio >= ALT_G3: return CTCAEGrade.GRADE4
    elif ratio >= ALT_G2: return CTCAEGrade.GRADE3
    elif ratio >= ALT_G1: return CTCAEGrade.GRADE2
    return CTCAEGrade.GRADE0

def grade_ast(visit) -> CTCAEGrade:
    ratio = visit.labs.ast_uln_ratio
    if ratio >= AST_G3: return CTCAEGrade.GRADE4
    elif ratio >= AST_G2: return CTCAEGrade.GRADE3
    elif ratio >= AST_G1: return CTCAEGrade.GRADE2
    return CTCAEGrade.GRADE0

def grade_lvef(lvef: float) -> CTCAEGrade:
    if lvef < LVEF_G3: return CTCAEGrade.GRADE3
    return CTCAEGrade.GRADE0

def update_toxicity(visit):
    visit.toxicity.thrombocytopenia = grade_platelets(visit.labs.platelets)
    visit.toxicity.neutropenia = grade_anc(visit.labs.anc)
    alt_grade = grade_alt(visit)
    ast_grade = grade_ast(visit)
    visit.toxicity.hepatotoxicity = max(alt_grade,ast_grade)
    visit.toxicity.cardiotoxicity = grade_lvef(visit.labs.lvef)

def update_tumor_assessment(patient, visit):
    tumor = patient.physiology.tumor
    baseline_burden = max(
        tumor.baseline_burden,
        0.01
    )

    nadir_burden = max(
        tumor.nadir_burden,
        0.01
    )

    percent_change_from_baseline = (
        (
            tumor.burden
            - baseline_burden
        )
        / baseline_burden
    ) * 100.0

   
    percent_change_from_nadir = (
        (
            tumor.burden
            - nadir_burden
        )
        / nadir_burden
    ) * 100.0

  
    visit.tumor.percent_change = (
        percent_change_from_baseline
    )

    # =========================================================
    # RESPONSE CLASSIFICATION
    # =========================================================

    # CR:
    # Very small residual tumor burden
    if tumor.burden <= 0.05:

        visit.tumor.response = (
            RECISTResponse.CR
        )

    # PD:
    # Tumor has increased >=20% from its nadir
    elif percent_change_from_nadir >= 20.0:

        visit.tumor.response = (
            RECISTResponse.PD
        )

    # PR:
    # Tumor has decreased >=30% from baseline
    elif percent_change_from_baseline <= -30.0:

        visit.tumor.response = (
            RECISTResponse.PR
        )

    # SD:
    # Neither sufficient shrinkage nor progression
    else:

        visit.tumor.response = (
            RECISTResponse.SD
        )



###############################################################################
# Main PD Simulation - DAILY LOOP
###############################################################################

def simulate_pd(patient, visit,simulation_days):
   
    # 1. Daily loop for fast changing organs
    for day in range(1, simulation_days + 1):
        update_platelets_daily(patient, visit, day)
        update_anc_daily(patient, visit, day)
        update_liver_daily(patient, visit, day)

    # 2. Once per cycle for slow organs
    update_heart(patient, visit)
    update_tumor(patient, visit)
    update_physiology(patient)

    # 3. Grade at end of cycle
    update_toxicity(visit)
    update_tumor_assessment(patient, visit)

   
