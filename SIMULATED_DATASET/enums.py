

from enum import Enum

# ============================================================
# Demographics
# ============================================================

class Sex(str, Enum):
    FEMALE = "Female"
    MALE = "Male"

class Race(str, Enum):
    WHITE = "White"
    ASIAN = "Asian"
    BLACK = "Black"
    OTHER = "Other"

# ============================================================
# Performance Status
# ============================================================

class ECOG(int, Enum):
    ZERO = 0
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4

# ============================================================
# Treatment Status
# ============================================================

class TreatmentStatus(str, Enum):
    ON_TREATMENT = "ON_TREATMENT"
    HELD = "HELD"
    DISCONTINUED = "DISCONTINUED"
    COMPLETED = "COMPLETED"
    PROGRESSED = "PROGRESSED"
    DEATH = "DEATH"

# ============================================================
# Dose Levels
# ============================================================

class DoseLevel(str, Enum):
    FULL = "FULL"
    REDUCED_1 = "REDUCED_1"
    REDUCED_2 = "REDUCED_2"
    DISCONTINUE = "DISCONTINUE"

# ============================================================
# Visit Types
# ============================================================

class VisitType(str, Enum):
    BASELINE = "BASELINE"
    PRETREATMENT = "PRETREATMENT"
    INFUSION = "INFUSION"
    FOLLOW_UP = "FOLLOW_UP"
    DELAY = "DELAY"
    END_OF_TREATMENT = "END_OF_TREATMENT"

# ============================================================
# RECIST Response
# ============================================================

class RECISTResponse(str, Enum):
    CR = "Complete Response"
    PR = "Partial Response"
    SD = "Stable Disease"
    PD = "Progressive Disease"
    NE = "Not Evaluable"

# ============================================================
# CTCAE Grades
# ============================================================

class CTCAEGrade(int, Enum):
    GRADE0 = 0
    GRADE1 = 1
    GRADE2 = 2
    GRADE3 = 3
    GRADE4 = 4
    GRADE5 = 5

# ============================================================
# Organs
# ============================================================

class Organ(str, Enum):
    BONE_MARROW = "Bone Marrow"
    LIVER = "Liver"
    HEART = "Heart"
    TUMOR = "Tumor"
    SYSTEMIC = "Systemic"

# ============================================================
# Distribution Types
# Used by population.py
# ============================================================

class DistributionType(str, Enum):
    NORMAL = "normal"
    TRUNCATED_NORMAL = "truncated_normal"
    LOGNORMAL = "lognormal"
    UNIFORM = "uniform"
    BERNOULLI = "bernoulli"
    CATEGORICAL = "categorical"
    CONSTANT = "constant"

# ============================================================
# Evidence Quality
# Used to document simulator assumptions
# ============================================================

class EvidenceLevel(str, Enum):
    CLINICAL_TRIAL = "Clinical Trial"
    FDA_LABEL = "FDA Label"
    EMA_LABEL = "EMA Label"
    REAL_WORLD = "Real World"
    LITERATURE = "Literature"
    EXPERT_ASSUMPTION = "Expert Assumption"