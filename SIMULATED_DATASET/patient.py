from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional,TYPE_CHECKING
from SIMULATED_DATASET.constants import (
    MAX_FRAILTY,
    MAX_RECOVERY,
    MAX_RESERVE,
    MAX_TUMOR_BURDEN,
    MAX_RESISTANCE,
    MAX_SENSITIVITY,
    MIN_FRAILTY,
    MIN_RECOVERY,
    MIN_RESERVE,
    MIN_TUMOR_BURDEN,
    MIN_RESISTANCE,
    MIN_SENSITIVITY,
    MIN_MARROW_RESERVE,
    MAX_MARROW_RESERVE,
    MIN_MARROW_REGENERATION,
    MAX_MARROW_REGENERATION,
    MIN_MARROW_SENSITIVITY,
    MAX_MARROW_SENSITIVITY,
    MIN_REGENERATION,
    MAX_REGENERATION,
    MIN_GROWTH_RATE,
    MAX_GROWTH_RATE,
)

from SIMULATED_DATASET.enums import (
    DoseLevel,
    ECOG,
    Race,
    RECISTResponse,
    Sex,
    TreatmentStatus,
)

if TYPE_CHECKING:
 from SIMULATED_DATASET.visit import Visit

# ============================================================
# Hidden Organ States
# ============================================================

@dataclass
class BoneMarrowState:
    reserve: float
    regeneration_rate: float
    sensitivity : float
    baseline_platelets: float
    baseline_anc: float
    cumulative_damage: float = 0.0

    def validate(self):

        assert MIN_MARROW_RESERVE <= self.reserve <= MAX_MARROW_RESERVE
        assert MIN_MARROW_REGENERATION <= self.regeneration_rate <= MAX_MARROW_REGENERATION
        assert MIN_MARROW_SENSITIVITY <= self.sensitivity <= MAX_MARROW_SENSITIVITY
        assert self.cumulative_damage >= 0.0

@dataclass
class LiverState:
    reserve: float
    regeneration_rate: float
    sensitivity: float
    baseline_alt: float
    baseline_ast: float
    cumulative_injury: float = 0.0

    def validate(self):

        assert MIN_RESERVE <= self.reserve <= MAX_RESERVE
        assert MIN_REGENERATION <= self.regeneration_rate <= MAX_REGENERATION
        assert self.cumulative_injury >= 0.0
        

@dataclass
class HeartState:
    reserve: float
    regeneration_rate: float
    sensitivity: float
    cumulative_damage: float = 0.0

    def validate(self):

        assert MIN_RESERVE <= self.reserve <= MAX_RESERVE
        assert MIN_REGENERATION <= self.regeneration_rate <= MAX_REGENERATION
        assert self.cumulative_damage >= 0.0
        assert MIN_SENSITIVITY <= self.sensitivity <= MAX_SENSITIVITY

@dataclass
class TumorState:
    burden: float
    baseline_burden : float
    nadir_burden : float
    growth_rate : float
    sensitivity: float
    resistance: float

    def validate(self):

        assert MIN_TUMOR_BURDEN <= self.burden <= MAX_TUMOR_BURDEN
        assert MIN_TUMOR_BURDEN <= self.baseline_burden <= MAX_TUMOR_BURDEN
        assert MIN_GROWTH_RATE <= self.growth_rate <= MAX_GROWTH_RATE
        assert MIN_SENSITIVITY <= self.sensitivity <= MAX_SENSITIVITY
        assert MIN_RESISTANCE <= self.resistance <= MAX_RESISTANCE

@dataclass
class SystemicState:
    frailty: float
    recovery_capacity: float
    inflammation: float

    def validate(self):

        assert MIN_FRAILTY <= self.frailty <= MAX_FRAILTY
        assert MIN_RECOVERY <= self.recovery_capacity <= MAX_RECOVERY
        assert 0.0 <= self.inflammation <= 1.0

# ============================================================
# Physiology Container
# ============================================================

@dataclass
class Physiology:

    marrow: BoneMarrowState
    liver: LiverState
    heart: HeartState
    tumor: TumorState
    systemic: SystemicState

    def validate(self):

        self.marrow.validate()
        self.liver.validate()
        self.heart.validate()
        self.tumor.validate()
        self.systemic.validate()

# ============================================================
# Demographics
# ============================================================

@dataclass
class Demographics:

    patient_id: str

    age: int

    sex: Sex

    race: Race

    height_cm: float

    weight_kg: float

    bmi: float

    bsa: float

# ============================================================
# Disease
# ============================================================

@dataclass
class Disease:

    ecog: ECOG

    liver_metastases: bool

    lung_metastases: bool

    bone_metastases: bool

    brain_metastases: bool

    prior_anthracycline: bool

    prior_therapy_lines: int

# ============================================================
# Dynamic Patient State
# ============================================================

@dataclass
class PatientState:

    cycle: int = 0
    treatment_status: TreatmentStatus = TreatmentStatus.ON_TREATMENT
    dose_level: DoseLevel = DoseLevel.FULL
    cumulative_dose_mg: float = 0.0
    cumulative_auc: float = 0.0
    consecutive_delays: int = 0
    progressed: bool = False
    discontinued: bool = False

# ============================================================
# Historical Clinical Events
# ============================================================

@dataclass
class PatientHistory:

    previous_grade3_platelets: bool = False
    previous_grade3_neutropenia: bool = False
    previous_grade3_liver: bool = False
    previous_lvef_event: bool = False

    number_holds: int = 0
    number_reductions: int = 0

    best_response: RECISTResponse = RECISTResponse.NE
    last_response: RECISTResponse = RECISTResponse.NE

    last_platelets: float = 0.0
    last_anc: float = 0.0
    last_alt: float = 0.0

# ============================================================
# Metadata
# ============================================================

@dataclass
class PatientMetadata:

    simulator_version: str
    population_name: str
    random_seed: int
    patient_index: int

# ============================================================
# Patient Object
# ============================================================

@dataclass
class Patient:

    demographics: Demographics

    disease: Disease

    physiology: Physiology

    state: PatientState = field(default_factory=PatientState)

    history: PatientHistory = field(default_factory=PatientHistory)

    metadata: Optional[PatientMetadata] = None

    visits: List["Visit"] = field(default_factory=list)

    def validate(self):

        self.physiology.validate()

        if self.demographics.age < 18:

            print("INVALID AGE:", self.demographics.age)
            print("PATIENT:", self.demographics.patient_id)


        assert self.demographics.age >=18
        assert self.demographics.height_cm > 0
        assert self.demographics.weight_kg > 0
        assert self.demographics.bmi > 0
        assert self.demographics.bsa > 0

    def add_visit(self, visit: "Visit"):

        self.visits.append(visit)

    @property
    def current_cycle(self):

        return self.state.cycle

    @property
    def current_dose_level(self):

        return self.state.dose_level

    @property
    def treatment_active(self):

        return self.state.treatment_status == TreatmentStatus.ON_TREATMENT