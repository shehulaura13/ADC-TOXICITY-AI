import random
import numpy as np
from SIMULATED_DATASET.generate_patient import generate_population
from SIMULATED_DATASET.treatment import simulate_treatment
from SIMULATED_DATASET.constants import DEFAULT_NUMBER_OF_PATIENTS
from SIMULATED_DATASET.simulator_config import (
    FINAL_DATASET_SEED,
    FINAL_DATASET_N,
    SIMULATOR_VERSION,
)


###############################################################################
# Clinical Trial
###############################################################################

class ClinicalTrial:
    """
    Container holding all simulated patients.
    """

    def __init__(self, patients):

        self.patients = patients

    @property
    def n_patients(self):

        return len(self.patients)

    @property
    def total_visits(self):

        return sum(
            len(patient.visits)
            for patient in self.patients
        )


###############################################################################
# Trial Simulation
###############################################################################

def simulate_trial(
    n_patients=DEFAULT_NUMBER_OF_PATIENTS,
    seed=None,
):
   
    # -------------------------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------------------------

    if seed is not None:

        random.seed(seed)
        np.random.seed(seed)

    # -------------------------------------------------------------------------
    # Generate population
    # -------------------------------------------------------------------------

    patients = generate_population(
        n_patients=n_patients,
    )

    # -------------------------------------------------------------------------
    # Simulate treatment
    # -------------------------------------------------------------------------

    completed = []

    for patient in patients:

        patient_cycles = simulate_treatment(
            patient,
        )

        completed.append(
            patient_cycles,
        )

    # -------------------------------------------------------------------------
    # Return trial
    # -------------------------------------------------------------------------

    return ClinicalTrial(
        completed,
    )


###############################################################################
# Final Dataset
###############################################################################

def simulate_final_trial():
    """
    Generate the frozen final simulator dataset.
    """

    return simulate_trial(
        n_patients=FINAL_DATASET_N,
        seed=FINAL_DATASET_SEED,
    )



if __name__ == "__main__":

    trial = simulate_final_trial()

    print("===================================")
    print("FINAL SIMULATOR RUN")
    print("===================================")

    print(
        f"Simulator version: {SIMULATOR_VERSION}"
    )

    print(
        f"Seed: {FINAL_DATASET_SEED}"
    )

    print(
        f"Patients: {trial.n_patients}"
    )

    print(
        f"Visits: {trial.total_visits}"
    )
