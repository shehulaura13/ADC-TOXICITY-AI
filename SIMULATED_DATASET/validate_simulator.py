from SIMULATED_DATASET.enums import (
    VisitType,
    DoseLevel,
    CTCAEGrade,
    RECISTResponse,
)

from SIMULATED_DATASET.constants import (
    # --------------------------------------------------------
    # Baseline eligibility
    # --------------------------------------------------------
    MIN_ELIGIBLE_AGE,
    MAX_ELIGIBLE_AGE,
    MIN_ELIGIBLE_LVEF,
    MIN_ELIGIBLE_ANC,
    MIN_ELIGIBLE_PLATELETS,
    MIN_ELIGIBLE_ALBUMIN,
    MAX_ELIGIBLE_ALT,
    MAX_ELIGIBLE_AST,
    MAX_ELIGIBLE_BILIRUBIN,

    # --------------------------------------------------------
    # Physiological simulation bounds
    # --------------------------------------------------------
    MIN_PHYSIO_PLATELETS,
    MIN_PHYSIO_ANC,
    MIN_PHYSIO_LVEF,
    MAX_PHYSIO_ALT,
    MAX_PHYSIO_AST,

    MAX_ALBUMIN_ALLOWED,
    MIN_ALBUMIN_ALLOWED,
    MAX_BILIRUBIN_ALLOWED,
    MIN_BILIRUBIN_ALLOWED,

    MIN_RESERVE,
    MAX_RESERVE,
    DOSE_LEVELS,
)


# ============================================================
# BASIC ASSERTION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


# ============================================================
# PATIENT VALIDATION
# ============================================================

def validate_patient(patient):

    patient_id = patient.demographics.patient_id

    # --------------------------------------------------------
    # 1. Demographics
    # --------------------------------------------------------

    check(
        MIN_ELIGIBLE_AGE
        <= patient.demographics.age
        <= MAX_ELIGIBLE_AGE,
        f"{patient_id}: invalid age "
        f"{patient.demographics.age}",
    )

    check(
        patient.demographics.height_cm > 0,
        f"{patient_id}: invalid height",
    )

    check(
        patient.demographics.weight_kg > 0,
        f"{patient_id}: invalid weight",
    )

    check(
        patient.demographics.bmi > 0,
        f"{patient_id}: invalid BMI",
    )

    check(
        patient.demographics.bsa > 0,
        f"{patient_id}: invalid BSA",
    )

    # --------------------------------------------------------
    # 2. Visits must exist
    # --------------------------------------------------------

    check(
        len(patient.visits) >= 1,
        f"{patient_id}: no visits",
    )

    # --------------------------------------------------------
    # 3. First visit must be baseline
    # --------------------------------------------------------

    baseline = patient.visits[0]

    check(
        baseline.visit_type == VisitType.BASELINE,
        f"{patient_id}: first visit is not baseline",
    )

    check(
        baseline.cycle == 0,
        f"{patient_id}: baseline cycle != 0",
    )

    # --------------------------------------------------------
    # 4. Baseline eligibility
    # --------------------------------------------------------

    labs = baseline.labs

    check(
        labs.lvef >= MIN_ELIGIBLE_LVEF,
        f"{patient_id}: baseline LVEF below eligibility",
    )

    check(
        labs.anc >= MIN_ELIGIBLE_ANC,
        f"{patient_id}: baseline ANC below eligibility",
    )

    check(
        labs.platelets >= MIN_ELIGIBLE_PLATELETS,
        f"{patient_id}: baseline platelets below eligibility",
    )

    check(
        labs.albumin >= MIN_ELIGIBLE_ALBUMIN,
        f"{patient_id}: baseline albumin below eligibility",
    )

    check(
        labs.alt <= MAX_ELIGIBLE_ALT,
        f"{patient_id}: baseline ALT above eligibility",
    )

    check(
        labs.ast <= MAX_ELIGIBLE_AST,
        f"{patient_id}: baseline AST above eligibility",
    )

    check(
        labs.bilirubin <= MAX_ELIGIBLE_BILIRUBIN,
        f"{patient_id}: baseline bilirubin above eligibility",
    )

    # --------------------------------------------------------
    # 5. Chronological order
    # --------------------------------------------------------

    previous_date = baseline.visit_date

    for visit in patient.visits[1:]:

        check(
            visit.visit_date >= previous_date,
            f"{patient_id}: visit dates not chronological",
        )

        previous_date = visit.visit_date

    # --------------------------------------------------------
    # 6. Laboratory validity
    # --------------------------------------------------------

    for visit in patient.visits:

        labs = visit.labs

        check(
            labs.platelets >= MIN_PHYSIO_PLATELETS,
            f"{patient_id}: impossible platelets "
            f"{labs.platelets}",
        )

        check(
            labs.anc >= MIN_PHYSIO_ANC,
            f"{patient_id}: impossible ANC "
            f"{labs.anc}",
        )

        check(
            MIN_PHYSIO_LVEF
            <= labs.lvef
            <= 100,
            f"{patient_id}: impossible LVEF "
            f"{labs.lvef}",
        )

        check(
            0 <= labs.alt <= MAX_PHYSIO_ALT,
            f"{patient_id}: impossible ALT "
            f"{labs.alt}",
        )

        check(
            0 <= labs.ast <= MAX_PHYSIO_AST,
            f"{patient_id}: impossible AST "
            f"{labs.ast}",
        )

        check(
            MIN_BILIRUBIN_ALLOWED
            <= labs.bilirubin
            <= MAX_BILIRUBIN_ALLOWED,
            f"{patient_id}: impossible bilirubin "
            f"{labs.bilirubin}",
        )

        check(
            MIN_ALBUMIN_ALLOWED
            <= labs.albumin
            <= MAX_ALBUMIN_ALLOWED,
            f"{patient_id}: impossible albumin "
            f"{labs.albumin}",
        )

        check(
            labs.hemoglobin >= 0,
            f"{patient_id}: negative hemoglobin",
        )

        check(
            labs.alp >= 0,
            f"{patient_id}: negative ALP",
        )

    # --------------------------------------------------------
    # 7. Exposure validity
    # --------------------------------------------------------
   




    for visit in patient.visits:

        if visit.decision.treatment_given:

            check(
                visit.exposure.dose_mg_per_kg > 0,
                f"{patient_id}: treatment given "
                f"but dose is zero",
            )

            check(
                visit.exposure.dose_mg > 0,
                f"{patient_id}: treatment given "
                f"but dose_mg is zero",
            )

            check(
                visit.exposure.auc >= 0,
                f"{patient_id}: negative AUC",
            )

            check(
                visit.exposure.cmax >= 0,
                f"{patient_id}: negative Cmax",
            )

        else:

            check(
                visit.exposure.dose_mg >= 0,
                f"{patient_id}: negative dose",
            )

            check(
                visit.exposure.auc >= 0,
                f"{patient_id}: negative AUC",
            )

    # --------------------------------------------------------
    # 8. Treatment consistency
    # --------------------------------------------------------

    for visit in patient.visits:

        decision = visit.decision

        if decision.discontinue:

            check(
                not decision.treatment_given,
                f"{patient_id}: treatment given "
                f"after discontinuation",
            )

        if decision.dose_delay:

            check(
                not decision.treatment_given,
                f"{patient_id}: treatment given "
                f"during delay",
            )

        if decision.treatment_given:

            check(
                decision.dose_level in DOSE_LEVELS,
                f"{patient_id}: invalid dose level",
            )


        

    # --------------------------------------------------------
    # 9. Tumor response consistency
    # --------------------------------------------------------

    progressed = False

    for visit in patient.visits:

    # ----------------------------------------------------
    # If the patient had already progressed on a PREVIOUS
    # visit, no later treatment is allowed.
    # ----------------------------------------------------

        if progressed:

            check(
                visit.decision.treatment_given is False,
                f"{patient_id}: treatment given "
                f"after previous PD",
            )

            check(
                visit.decision.discontinue is True,
                f"{patient_id}: treatment not discontinued "
                f"after previous PD",
            )

    # ----------------------------------------------------
    # A PD discovered on THIS visit is allowed to have
    # treatment_given=True because treatment may have been
    # administered before the tumor assessment.
    # ----------------------------------------------------

    if visit.tumor.response == RECISTResponse.PD:

        progressed = True



    # --------------------------------------------------------
    # 10. Physiological state
    # --------------------------------------------------------

    physiology = patient.physiology

    check(
        MIN_RESERVE
        <= physiology.liver.reserve
        <= MAX_RESERVE,
        f"{patient_id}: invalid liver reserve",
    )

    check(
        MIN_RESERVE
        <= physiology.heart.reserve
        <= MAX_RESERVE,
        f"{patient_id}: invalid heart reserve",
    )

    check(
        physiology.liver.cumulative_injury >= 0,
        f"{patient_id}: negative liver injury",
    )

    check(
        physiology.heart.cumulative_damage >= 0,
        f"{patient_id}: negative cardiac damage",
    )

    check(
        physiology.marrow.cumulative_damage >= 0,
        f"{patient_id}: negative marrow damage",
    )


# ============================================================
# COHORT VALIDATION
# ============================================================

def validate_cohort(patients):

    print("\n==============================")
    print("SIMULATOR VALIDATION")
    print("==============================")

    for i, patient in enumerate(patients, start=1):

        validate_patient(patient)

        if i % 100 == 0:

            print(
                f"Validated {i}/{len(patients)} patients"
            )

    print("\nVALIDATION PASSED")
    print(
        f"Patients validated: {len(patients)}"
    )


# ============================================================
# OPTIONAL SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    from SIMULATED_DATASET.population import (
        get_population,
    )

    from SIMULATED_DATASET.generate_patient import (
        generate_patient,
    )

    from SIMULATED_DATASET.treatment import (
        simulate_treatment,
    )

    import random
    import numpy as np

    SEED = 20260814
    N_PATIENTS = 1000

    random.seed(SEED)
    np.random.seed(SEED)

    population = get_population("EMILIA")

    patients = []

    for i in range(1, N_PATIENTS + 1):

        patient = generate_patient(
            patient_index=i,
            population_name="EMILIA",
        )

        simulate_treatment(patient)

        patients.append(patient)

    validate_cohort(patients)

