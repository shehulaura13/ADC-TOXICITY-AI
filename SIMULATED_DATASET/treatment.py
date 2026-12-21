from copy import deepcopy
from datetime import timedelta
from SIMULATED_DATASET.pk import simulate_pk
from SIMULATED_DATASET.pd import simulate_pd
from SIMULATED_DATASET.visit import (
    Visit,
    Exposure,
    Toxicity,
    TumorAssessment,
    TreatmentDecision,
)

from SIMULATED_DATASET.enums import (
    CTCAEGrade,
    RECISTResponse,
    DoseLevel,
    VisitType,
)

from SIMULATED_DATASET.constants import (
    DOSE_LEVELS,
    MAX_NUMBER_OF_CYCLES,
    CYCLE_LENGTH_DAYS,
    DELAY_INTERVAL_DAYS,
)
###############################################################################
# Visit Creation
###############################################################################

def create_next_visit(patient):

    previous = patient.visits[-1]

    if previous.decision.dose_delay:

        visit_type = VisitType.DELAY
        days = DELAY_INTERVAL_DAYS

    else:

        visit_type = VisitType.INFUSION
        days = CYCLE_LENGTH_DAYS

    visit = Visit(

        patient_id=patient.demographics.patient_id,

        cycle=previous.cycle + 1,

        visit_type=visit_type,

        visit_date=(
            previous.visit_date + timedelta(days=days)
            if previous.visit_date
            else None
        ),

        labs=deepcopy(previous.labs),

        exposure=Exposure(),

        toxicity=Toxicity(),

        tumor=TumorAssessment(),

        decision=TreatmentDecision(),

    )

    return visit
###############################################################################
# Dose Ladder
###############################################################################

def next_dose_level(current_level):

    if current_level == DoseLevel.FULL:
        return DoseLevel.REDUCED_1

    if current_level == DoseLevel.REDUCED_1:
        return DoseLevel.REDUCED_2

    return None
###############################################################################
# Platelets
###############################################################################

def evaluate_platelets(previous):

    grade = previous.toxicity.thrombocytopenia

    if grade == CTCAEGrade.GRADE4:

        return dict(
            delay=True,
            reduce=True,
            stop=False,
            reason="Grade 4 thrombocytopenia",
        )

    if grade == CTCAEGrade.GRADE3:

        return dict(
            delay=True,
            reduce=False,
            stop=False,
            reason="Grade 3 thrombocytopenia",
        )

    return None
###############################################################################
# Neutropenia
###############################################################################

def evaluate_neutropenia(previous):

    if previous.toxicity.neutropenia >= CTCAEGrade.GRADE4:

        return dict(
            delay=True,
            reduce=True,
            stop=False,
            reason="Grade 4 neutropenia",
        )

    if previous.toxicity.neutropenia >= CTCAEGrade.GRADE3:

        return dict(
            delay=True,
            reduce=False,
            stop=False,
            reason="Grade 3 neutropenia",
        )

    return None
###############################################################################
# Liver
###############################################################################
def evaluate_liver(previous):

    if previous.labs.hys_law:

        return dict(
            delay=False,
            reduce=False,
            stop=True,
            reason="Hy's Law",
        )

    grade = previous.toxicity.hepatotoxicity

    if grade == CTCAEGrade.GRADE4:

        return dict(
            delay=False,
            reduce=False,
            stop=True,
            reason="Grade 4 hepatotoxicity",
        )

    if grade == CTCAEGrade.GRADE3:

        return dict(
            delay=True,
            reduce=True,
            stop=False,
            reason="Grade 3 hepatotoxicity",
        )

    return None


###############################################################################
# Cardiac
###############################################################################

def evaluate_cardiac(previous):

    if previous.toxicity.cardiotoxicity >= CTCAEGrade.GRADE3:

        return dict(
            delay=False,
            reduce=False,
            stop=True,
            reason="Cardiac toxicity",
        )

    return None
###############################################################################
# Disease Progression
###############################################################################

def evaluate_progression(previous):

    if previous.tumor.response == RECISTResponse.PD:

        return dict(
            delay=False,
            reduce=False,
            stop=True,
            reason="Disease progression",
        )

    return None
###############################################################################
# Treatment Decision
###############################################################################

def evaluate_treatment(patient, visit):

    previous = patient.visits[-1]

    decision = visit.decision

    decision.dose_level = previous.decision.dose_level

    rules = [

        evaluate_platelets(previous),

        evaluate_neutropenia(previous),

        evaluate_liver(previous),

        evaluate_cardiac(previous),

        evaluate_progression(previous),

    ]

    for rule in rules:

        if rule is None:
            continue

        if rule["stop"]:

            decision.discontinue = True
            decision.treatment_given = False
            decision.eligible = False
            decision.reason = rule["reason"]

            return

        if rule["delay"]:

            decision.dose_delay = True
            decision.treatment_given = False
            decision.reason = rule["reason"]

        if rule["reduce"]:

            new_level = next_dose_level(
                decision.dose_level
            )

            if new_level is None:

                decision.discontinue = True
                decision.eligible = False
                decision.treatment_given = False
                decision.reason = (
                    "No remaining dose reductions"
                )

                return

            decision.dose_reduction = True
            decision.dose_level = new_level

    if previous.cycle >= MAX_NUMBER_OF_CYCLES:
       
        decision.discontinue = True
        decision.eligible = False
        decision.treatment_given = False
        
        decision.reason = "Maximum number of cycles"
        

        return

    if (
        not decision.discontinue
        and
        not decision.dose_delay
    ):

        decision.eligible = True
        decision.treatment_given = True

    visit.exposure.dose_mg_per_kg = DOSE_LEVELS[
        decision.dose_level
    ]

    if patient.state.consecutive_delays >= 2:

        new_level = next_dose_level(decision.dose_level)

        if new_level is not None:
           decision.dose_reduction = True
           decision.dose_level = new_level
           visit.exposure.dose_mg_per_kg = DOSE_LEVELS[decision.dose_level]

        else:
           decision.discontinue = True
           decision.treatment_given = False
           decision.eligible = False
           decision.reason = "Persistent toxicity despite delays"
           return


###############################################################################
# Single Treatment Cycle
###############################################################################
def simulate_cycle(patient):

    visit = create_next_visit(patient)

    evaluate_treatment(
        patient,
        visit,
    )

    if visit.decision.discontinue:
        patient.add_visit(visit)
        return False

    if visit.decision.treatment_given:
        simulate_pk(
            patient,
            visit,
        )
        simulate_pd(
            patient,
            visit,
            simulation_days=CYCLE_LENGTH_DAYS,
        )

    else:
        # No Kadcyla this week
        visit.exposure = Exposure()
        simulate_pd(
            patient,
            visit,
            simulation_days= DELAY_INTERVAL_DAYS,
        )

    if visit.decision.dose_delay:
        patient.state.consecutive_delays += 1
    else:
        patient.state.consecutive_delays = 0

   

    patient.state.cycle += 1
    patient.state.dose_level = visit.decision.dose_level
    patient.state.cumulative_dose_mg += visit.exposure.dose_mg
    patient.state.cumulative_auc += visit.exposure.auc

    patient.add_visit(visit)

    return True




###############################################################################
# Full Treatment Course
###############################################################################

def simulate_treatment(patient):
    """
    Simulate treatment until discontinuation.
    """

    while True:

        continue_treatment = simulate_cycle(
            patient
        )

        if not continue_treatment:
            break

    return patient

