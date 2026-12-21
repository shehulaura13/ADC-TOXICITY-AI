from SIMULATED_DATASET.enums import DoseLevel

# ============================================================
# Laboratory Upper Limits of Normal (ULN)
# Based on Roche Kadcyla SmPC / Common Clinical Reference
# ============================================================

ALT_ULN = 40.0          # U/L
AST_ULN = 37.0          # U/L
ALP_ULN = 120.0         # U/L
TBIL_ULN = 1.2          # mg/dL

# ============================================================
# Laboratory Lower Limits of Normal (LLN)
# ============================================================

ALBUMIN_LLN = 3.5       # g/dL
HEMOGLOBIN_LLN = 12.0   # g/dL
ANC_LLN = 1.5           # x10^9/L
PLATELET_LLN = 150.0    # x10^9/L

# ============================================================
# Kadcyla Treatment Constants
# ============================================================

KADCYLA_DOSE_MG_PER_KG = 3.6
CYCLE_LENGTH_DAYS = 21
MAX_NUMBER_OF_CYCLES = 18
DELAY_INTERVAL_DAYS = 7

# ============================================================
# Dose Levels
# ============================================================

DOSE_LEVELS = {
    DoseLevel.FULL: 3.6,
    DoseLevel.REDUCED_1: 3.0,
    DoseLevel.REDUCED_2: 2.4,
}

# ============================================================
# Eligibility Criteria
# ============================================================

MIN_ELIGIBLE_AGE = 18
MAX_ELIGIBLE_AGE = 90
MIN_ELIGIBLE_LVEF = 50.0
MIN_ELIGIBLE_ANC = 1.5
MIN_ELIGIBLE_PLATELETS = 100.0
MIN_ELIGIBLE_ALBUMIN = 2.5
MAX_ELIGIBLE_ALT = 2.5 * ALT_ULN
MAX_ELIGIBLE_AST = 2.5 * AST_ULN
MAX_ELIGIBLE_BILIRUBIN = 1.5 * TBIL_ULN

# ============================================================
# Physiological Reserve Scale
# ============================================================

MIN_RESERVE = 0.0
MAX_RESERVE = 1.0
BASELINE_RESERVE = 1.0

# ============================================================
# Frailty Scale
# ============================================================

MIN_FRAILTY = 0.0
MAX_FRAILTY = 1.0
BASELINE_FRAILTY = 0.30
FRAILTY_REGENERATION_WEIGHT = 0.25
AGE_FRAILTY_WEIGHT = 0.30
ECOG_FRAILTY_WEIGHT = 0.20
RECOVERY_FRAILTY_WEIGHT = 0.40
FRAILTY_CL_WEIGHT = 0.25

# ============================================================
# Recovery Capacity
# ============================================================

MIN_RECOVERY = 0.0
MAX_RECOVERY = 1.0
BASELINE_RECOVERY = 0.70
RECOVERY_FACTOR = 0.80

# ============================================================
# Tumor Biology
# ============================================================

MIN_TUMOR_BURDEN = 0.10
MAX_TUMOR_BURDEN = 1.0
BASE_TUMOR_BURDEN = 0.50
TUMOR_GROWTH_RATE = 0.014
BASE_TUMOR_SENSITIVITY = 0.75
BASE_TUMOR_RESISTANCE = 0.08
TUMOR_SITE_WEIGHT = 0.10
TUMOR_KILL_RATE = 0.16
TUMOR_MIN_SENSITIVITY = 0.40
TUMOR_MAX_RESISTENCE = 0.90
TUMOR_RESISTANCE_INCREASE_PER_CYCLE = 0.08
TUMOR_RESISTANCE_LAG_CYCLES = 3
MIN_GROWTH_RATE = 0.0
MAX_GROWTH_RATE = 0.1

# ============================================================
# Body Size Limits
# ============================================================

MIN_HEIGHT_CM = 140.0
MAX_HEIGHT_CM = 200.0
MIN_WEIGHT_KG = 35.0
MAX_WEIGHT_KG = 150.0
MIN_BMI = 15.0
MAX_BMI = 50.0

# ============================================================
# Simulation Defaults
# ============================================================
DEFAULT_POPULATION = "EMILIA"

# ============================================================
# Biological Limits
# Used by validators
# ============================================================

MAX_PHYSIO_ALT = 2000.0
MAX_PHYSIO_AST = 2000.0
MAX_PHYSIO_PLATELETS_ = 1000.0
MIN_PHYSIO_PLATELETS = 5.0
MIN_PHYSIO_ANC = 0.05
MAX_ALBUMIN_ALLOWED = 6.0
MIN_ALBUMIN_ALLOWED = 1.0
MAX_BILIRUBIN_ALLOWED = 20.0
MIN_BILIRUBIN_ALLOWED = 0.1

# ============================================================
# Numerical Safety
# ============================================================

EPSILON = 1e-8

# ============================================================
# Regeneration
# ============================================================
BASE_REGENERATION = 0.85
MIN_REGENERATION = 0.0
MAX_REGENERATION = 1.0

# ============================================================
METASTASIS_INFLAMMATION_WEIGHT = 0.08

# ============================================================
#Sensitivity
# ============================================================

MIN_SENSITIVITY = 0.0
MAX_SENSITIVITY = 1.0
THERAPY_SENSITIVITY_PENALTY = 0.08
# ============================================================

# ============================================================
#Resistance
# ============================================================

THERAPY_RESISTANCE_WEIGHT = 0.10
METASTATIC_RESISTANCE_WEIGHT = 0.05
MIN_RESISTANCE = 0.0
MAX_RESISTANCE = 1.0

# ============================================================
# Pharmacokinetics (Kadcyla)
# ============================================================

STANDARD_DOSE_MG_PER_KG = 3.6
BASE_CLEARANCE = 0.68          # L/day
BASE_VOLUME = 3.13             # L
ALBUMIN_CL_WEIGHT = 0.12
AGE_CL_WEIGHT = 0.002
LIVER_CL_WEIGHT = 0.20
MIN_CLEARANCE = 0.30
MAX_CLEARANCE = 1.50
MIN_VOLUME = 2.0
MAX_VOLUME = 6.0

# ============================================================
# Pharmacodynamics (Kadcyla)
# ============================================================

# Bone marrow
PLATELET_SENSITIVITY = 0.275
ANC_SENSITIVITY = 0.019
MARROW_RECOVERY_RATE = 0.22
MIN_PLATELETS = 5.0
MIN_ANC = 0.05
MARROW_FRAILTY_WEIGHT = 0.15
ANTHRACYCLINE_MARROW_PENALTY = 0.10
LOW_ANC_PENALTY = 0.08
LOW_PLATELET_PENALTY = 0.06
MIN_MARROW_SENSITIVITY = 0.5
MAX_MARROW_SENSITIVITY =  1.5
MIN_MARROW_RESERVE = 0.0
MAX_MARROW_RESERVE = 1.0
MIN_MARROW_REGENERATION = 0.0
MAX_MARROW_REGENERATION = 1.0

# Liver
ALT_SENSITIVITY = 8
AST_SENSITIVITY = 6
LIVER_SENSITIVITY = 1.0
LIVER_RECOVERY_RATE = 0.08
MAX_ALT = 2000.0
MAX_AST = 2000.0
LIVER_DAMAGE_ACCUMULATION = 0.010
LIVER_DAMAGE_RECOVERY = 0.010
ALBUMIN_DECLINE = 0.020
ALBUMIN_RECOVERY = 0.010
BILIRUBIN_INCREASE = 0.015
BILIRUBIN_RECOVERY = 0.020
LIVER_FRAILTY_WEIGHT = 0.10
LIVER_METASTASIS_PENALTY = 0.15
ALT_PENALTY = 0.05
AST_PENALTY = 0.05
BASE_LIVER_REGENERATION = 0.82
LIVER_REGENERATION_FRAILTY_WEIGHT = 0.18
ALBUMIN_FRAILTY_WEIGHT = 0.25

# Cardiac
LVEF_SENSITIVITY = 0.01
CARDIAC_RECOVERY_RATE = 0.08
MIN_PHYSIO_LVEF = 10.0
MAX_LVEF = 80.0
HEART_FRAILTY_WEIGHT = 0.12
HEART_ANTHRACYCLINE_PENALTY = 0.15

# ============================================================
# CTCAE Thresholds
# ============================================================

PLATELET_G1 = 75.0
PLATELET_G2 = 50.0
PLATELET_G3 = 25.0

ANC_G1 = 1.5
ANC_G2 = 1.0
ANC_G3 = 0.5

ALT_G1 = 3.0
ALT_G2 = 5.0
ALT_G3 = 20.0


AST_G1 = 3.0
AST_G2 = 5.0
AST_G3 = 20.0

LVEF_G3 = 40.0

# ============================================================
# Population
# ============================================================

DEFAULT_NUMBER_OF_PATIENTS = 1000
DEFAULT_RANDOM_SEED = 42
DEFAULT_POPULATION_NAME = DEFAULT_POPULATION




