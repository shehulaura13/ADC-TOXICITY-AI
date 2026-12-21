from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from typing import Optional
from SIMULATED_DATASET.enums import (
    CTCAEGrade,
    RECISTResponse,
    VisitType,
    DoseLevel
)
from SIMULATED_DATASET.constants import (
    ALT_ULN,
    AST_ULN,
    ALP_ULN,
    TBIL_ULN,
)

# ============================================================
# Observable Laboratory Values
# ============================================================

@dataclass
class LaboratoryResults:

    # Hematology
    platelets: float                  # x10^9/L
    anc: float                        # x10^9/L
    hemoglobin: float                 # g/dL

    # Liver
    alt: float                        # U/L
    ast: float                        # U/L
    alp: float                        # U/L
    bilirubin: float                  # mg/dL
    albumin: float                    # g/dL

    # Cardiac
    lvef: float                       # %

    def validate(self):

        assert self.platelets >= 0
        assert self.anc >= 0
        assert self.hemoglobin >= 0
        assert self.alt >= 0
        assert self.ast >= 0
        assert self.alp >= 0
        assert self.bilirubin >= 0
        assert self.albumin >= 0
        assert 0 <= self.lvef <= 100

    @property
    def alt_uln_ratio(self):
        return self.alt / ALT_ULN

    @property
    def ast_uln_ratio(self):
        return self.ast / AST_ULN

    @property
    def bilirubin_uln_ratio(self):
        return self.bilirubin / TBIL_ULN

    @property
    def alp_uln_ratio(self):
        return self.alp / ALP_ULN
    
    @property
    def hys_law(self):

        return (
        self.alt_uln_ratio >= 3
        and
        self.bilirubin_uln_ratio >= 2
        and
        self.alp_uln_ratio < 2)


# ============================================================
# Drug Exposure (PK)
# Filled later by pk.py
# ============================================================

@dataclass
class Exposure:

    dose_mg: float = 0.0
    dose_mg_per_kg: float = 0.0
    auc: float = 0.0
    cmax: float = 0.0
    clearance: float = 0.0
    concentration: float = 0.0

# ============================================================
# Toxicities (PD)
# Filled later by pd.py
# ============================================================

@dataclass
class Toxicity:

    thrombocytopenia: CTCAEGrade = CTCAEGrade.GRADE0
    neutropenia: CTCAEGrade = CTCAEGrade.GRADE0
    hepatotoxicity: CTCAEGrade = CTCAEGrade.GRADE0
    cardiotoxicity: CTCAEGrade = CTCAEGrade.GRADE0

# ============================================================
# Tumor Assessment
# ============================================================

@dataclass
class TumorAssessment:

    response: RECISTResponse = RECISTResponse.NE
    percent_change: float = 0.0

# ============================================================
# Treatment Decision
# Filled later by decision_rules.py
# ============================================================

@dataclass
class TreatmentDecision:

    eligible: bool = True

    treatment_given: bool = True

    dose_delay: bool = False

    dose_reduction: bool = False

    discontinue: bool = False

    dose_level : DoseLevel = DoseLevel.FULL

    reason: Optional[str] = None

# ============================================================
# Visit Object
# ============================================================

@dataclass
class Visit:

    patient_id: str

    cycle: int

    visit_type: VisitType

    visit_date: Optional[date] = None

    labs: Optional[LaboratoryResults] = None

    exposure: Exposure = field(default_factory=Exposure)

    toxicity: Toxicity = field(default_factory=Toxicity)

    tumor: TumorAssessment = field(default_factory=TumorAssessment)

    decision: TreatmentDecision = field(default_factory=TreatmentDecision)

    notes: Optional[str] = None

    def validate(self):

        if self.labs is not None:
            self.labs.validate()