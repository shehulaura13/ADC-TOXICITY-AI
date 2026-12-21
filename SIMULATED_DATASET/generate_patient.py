from __future__ import annotations
import random
import uuid
from SIMULATED_DATASET.biology import (
    calculate_bmi,
    calculate_bsa,
    create_physiology,
)
from SIMULATED_DATASET.patient import (
    Demographics,
    Disease,
    Patient,
    PatientMetadata,
)
from SIMULATED_DATASET.population import (
    PopulationDefinition,
    get_population,
)

from SIMULATED_DATASET.enums import (
    Sex,
    Race,
    ECOG,
    DoseLevel,
)

from SIMULATED_DATASET.visit import (
    LaboratoryResults,
    Visit,
    VisitType,
    TreatmentDecision,
)

from SIMULATED_DATASET.constants import (
    DEFAULT_RANDOM_SEED,
    MAX_ELIGIBLE_ALT,
    MAX_ELIGIBLE_AST,
    MAX_ELIGIBLE_BILIRUBIN,
    MIN_ELIGIBLE_ALBUMIN,
    MIN_ELIGIBLE_PLATELETS,
    MIN_ELIGIBLE_ANC,
    MIN_ELIGIBLE_LVEF
)
from SIMULATED_DATASET.simulator_config import (SIMULATOR_VERSION,)
from datetime import date

###############################################################################
# Generic sampling helpers
###############################################################################

def sample_normal(
    mean: float,
    sd: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
   

    value = random.gauss(mean, sd)

    if minimum is not None:
        value = max(minimum, value)

    if maximum is not None:
        value = min(maximum, value)

    return value


def sample_bool(probability: float) -> bool:
    """Sample a Bernoulli variable."""

    return random.random() < probability


def sample_choice(values, probabilities):
    """Weighted categorical sampling."""

    return random.choices(
        values,
        weights=probabilities,
        k=1,
    )[0]


###############################################################################
# Demographics
###############################################################################

def generate_demographics(
    population: PopulationDefinition,
) -> Demographics:
    """
    Generate patient demographics from the selected population.
    """

    patient_id = str(uuid.uuid4())

    age_dist = population.demographics.age.parameters
   
    age = round(
        sample_normal(
            age_dist["mean"],
            age_dist["sd"],
            minimum= age_dist["minimum"],
            maximum = age_dist["maximum"]
        )
    )

    sex_dist = population.demographics.sex.parameters

    sex = sample_choice(
        [
            Sex.FEMALE,
            Sex.MALE,
        ],
        [
            sex_dist["female"],
            sex_dist["male"],
        ],
    )

    race_dist = population.demographics.race.parameters

    race = sample_choice(
        [
            Race.WHITE,
            Race.BLACK,
            Race.ASIAN,
            Race.OTHER,
        ],
        [
            race_dist["white"],
            race_dist["black"],
            race_dist["asian"],
            race_dist["other"],
        ],
    )

    height_dist = population.demographics.height_cm.parameters

    height = sample_normal(
        height_dist["mean"],
        height_dist["sd"],
        minimum= height_dist["minimum"],
        maximum = height_dist["maximum"]
    )

    weight_dist = population.demographics.weight_kg.parameters

    weight = sample_normal(
        weight_dist["mean"],
        weight_dist["sd"],
        minimum= weight_dist["minimum"],
        maximum = weight_dist["maximum"]
    )

    bmi = calculate_bmi(
        height,
        weight,
    )

    bsa = calculate_bsa(
        height,
        weight,
    )

    demographics = Demographics(
        patient_id=patient_id,
        age=age,
        sex=sex,
        race=race,
        height_cm=height,
        weight_kg=weight,
        bmi=bmi,
        bsa=bsa,
    )

    return demographics


###############################################################################
# Disease
###############################################################################

def generate_disease(
    population: PopulationDefinition,
) -> Disease:
    """
    Generate baseline disease characteristics.
    """

    disease = population.disease

    ecog = sample_choice(
        [
            ECOG.ZERO,
            ECOG.ONE,
            ECOG.TWO,
        ],
        [
            disease.ecog.parameters["0"],
            disease.ecog.parameters["1"],
            disease.ecog.parameters["2"],
        ],
    )

    prior_therapy_lines = sample_choice(
        disease.prior_therapy_lines.parameters["values"],
        disease.prior_therapy_lines.parameters["weights"],
    )

    prior_anthracycline = sample_bool(
        disease.prior_anthracycline.parameters["probability"]
    )

    liver_metastases = sample_bool(
        disease.liver_metastases.parameters["probability"]
    )

    lung_metastases = sample_bool(
        disease.lung_metastases.parameters["probability"]
    )

    bone_metastases = sample_bool(
        disease.bone_metastases.parameters["probability"]
    )

    brain_metastases = sample_bool(
        disease.brain_metastases.parameters["probability"]
    )

    return Disease(
        ecog=ecog,
        liver_metastases=liver_metastases,
        lung_metastases=lung_metastases,
        bone_metastases=bone_metastases,
        brain_metastases=brain_metastases,
        prior_anthracycline=prior_anthracycline,
        prior_therapy_lines=prior_therapy_lines,
    )
###############################################################################
# Baseline Visit
###############################################################################
def baseline_is_eligible(labs):

    return (
        labs.platelets >= MIN_ELIGIBLE_PLATELETS
        and labs.anc >= MIN_ELIGIBLE_ANC
        and labs.lvef >= MIN_ELIGIBLE_LVEF
        and labs.albumin >= MIN_ELIGIBLE_ALBUMIN
        and labs.alt <= MAX_ELIGIBLE_ALT
        and labs.ast <= MAX_ELIGIBLE_AST
        and labs.bilirubin <= MAX_ELIGIBLE_BILIRUBIN
    )


def generate_baseline_visit(
    patient_id: str,
    population: PopulationDefinition,
) -> Visit:
    """
    Generate baseline (Cycle 0) clinical assessment.
    """

    labs = population.laboratories

    while True:

     laboratory_results = LaboratoryResults(

        # ---------------- Hematology ----------------

        platelets=sample_normal(
            labs.platelets.parameters["mean"],
            labs.platelets.parameters["sd"],
            minimum=50.0,
        ),

        anc=sample_normal(
            labs.anc.parameters["mean"],
            labs.anc.parameters["sd"],
            minimum=0.2,
        ),

        hemoglobin=sample_normal(
            labs.hemoglobin.parameters["mean"],
            labs.hemoglobin.parameters["sd"],
            minimum=6.0,
        ),

        # ---------------- Liver ----------------

        alt=sample_normal(
            labs.alt.parameters["mean"],
            labs.alt.parameters["sd"],
            minimum=5.0,
        ),

        ast=sample_normal(
            labs.ast.parameters["mean"],
            labs.ast.parameters["sd"],
            minimum=5.0,
        ),

        alp=sample_normal(
            labs.alp.parameters["mean"],
            labs.alp.parameters["sd"],
            minimum=20.0,
        ),

        bilirubin=sample_normal(
            labs.bilirubin.parameters["mean"],
            labs.bilirubin.parameters["sd"],
            minimum=0.1,
        ),

        albumin=sample_normal(
            labs.albumin.parameters["mean"],
            labs.albumin.parameters["sd"],
            minimum=2.0,
            maximum=5.5,
        ),

        # ---------------- Cardiac ----------------

        lvef=sample_normal(
            labs.lvef.parameters["mean"],
            labs.lvef.parameters["sd"],
            minimum=35.0,
            maximum=80.0,
        ),
    )
     
     if baseline_is_eligible(
        laboratory_results):
                              break

    laboratory_results.validate()

    return Visit(
        patient_id=patient_id,
        cycle=0,
        visit_type=VisitType.BASELINE,
        visit_date=date(2026, 1, 1),
        labs=laboratory_results,
        decision=TreatmentDecision(

        eligible=True,

        treatment_given=False,

        dose_delay=False,

        dose_reduction=False,

        discontinue=False,

        dose_level=DoseLevel.FULL,

        reason="Baseline assessment",
        ),




    )

   

   


###############################################################################
# Complete Patient
###############################################################################

def generate_patient(
    patient_index: int,
    population_name: str = "EMILIA",
) -> Patient:
    """
    Generate one complete virtual Kadcyla patient.
    """

    population = get_population(population_name)

    demographics = generate_demographics(population)

    disease = generate_disease(population)

    baseline_visit = generate_baseline_visit(
        demographics.patient_id,
        population,
    )

    physiology = create_physiology(
        demographics=demographics,
        disease=disease,
        baseline_albumin=baseline_visit.labs.albumin,
        baseline_anc=baseline_visit.labs.anc,
        baseline_platelets=baseline_visit.labs.platelets,
        baseline_alt=baseline_visit.labs.alt,
        baseline_ast=baseline_visit.labs.ast,
    )

    metadata = PatientMetadata(
        simulator_version=SIMULATOR_VERSION,
        population_name=population_name,
        random_seed=DEFAULT_RANDOM_SEED,
        patient_index=patient_index,
    )

    patient = Patient(
        demographics=demographics,
        disease=disease,
        physiology=physiology,
        metadata=metadata,
    )

    patient.add_visit(baseline_visit)

    patient.validate()

    return patient
###############################################################################
# Generate Population
###############################################################################

def generate_population(
    n_patients: int,
    population_name: str = "EMILIA",
    random_seed: int | None = None,
) -> list[Patient]:
  

    if random_seed is not None:
        random.seed(random_seed)

    patients: list[Patient] = []

    for patient_index in range(1, n_patients + 1):

        patient = generate_patient(
            patient_index=patient_index,
            population_name=population_name,
        )

        patients.append(patient)

    return patients


###############################################################################
# Validation
###############################################################################

def validate_population(
    patients: list[Patient],
) -> None:
    """
    Validate an entire cohort.
    """

    for patient in patients:

        patient.validate()

        for visit in patient.visits:

            visit.validate()


###############################################################################
# Example
###############################################################################

if __name__ == "__main__":

    patients = generate_population(
        n_patients=10,
        population_name="EMILIA",
        random_seed=DEFAULT_RANDOM_SEED,
    )

    validate_population(
        patients
    )

    print(
        f"Successfully generated {len(patients)} virtual patients."
    )

    print()

    first = patients[0]

    print(
        f"Patient ID : {first.demographics.patient_id}"
    )

    print(
        f"Age        : {first.demographics.age}"
    )

    print(
        f"BSA        : {first.demographics.bsa:.2f}"
    )

    print(
        f"ECOG       : {first.disease.ecog.name}"
    )

    print(
        f"Albumin    : {first.visits[0].labs.albumin:.2f}"
    )

    print(
        f"ANC        : {first.visits[0].labs.anc:.2f}"
    )

    print(
        f"Platelets  : {first.visits[0].labs.platelets:.1f}"
    )


