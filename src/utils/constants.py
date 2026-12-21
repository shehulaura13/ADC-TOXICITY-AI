# ============================================================
# TOXICITY MAPPING
# ============================================================

TOXICITY_MAP = {
    # Hematologic
    "NEUTROPENIA": "ANC",
    "THROMBOCYTOPENIA": "PLT",
    "PLATELET COUNT DECREASED": "PLT",

    # Liver
    "HEPATOTOXICITY": "LIVER",
    "ALT INCREASED": "LIVER",
    "AST INCREASED": "LIVER",
    "HYPERBILIRUBINEMIA": "LIVER",

    # Cardiac
    "LVEF DECREASED": "CARDIAC",
    "HEART FAILURE": "CARDIAC",
}


# ============================================================
# SYNTHETIC OBSERVATION MISSINGNESS
# ============================================================

MISSINGNESS_CONFIG = {
    "ALT": 0.03,
    "AST": 0.03,
    "ALB": 0.03,
    "ANC": 0.02,
    "PLAT": 0.02,
    "ECOG": 0.05,
    "LVEF": 0.25,
}


# ============================================================
# TOXICITY OUTCOMES
# ============================================================



CURRENT_TOXICITY_COLUMNS = [
    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
]


PREDICTION_TARGET_COLUMNS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


CURRENT_TO_NEXT_TARGET = dict(
    zip(
        CURRENT_TOXICITY_COLUMNS,
        PREDICTION_TARGET_COLUMNS,
    )
)



# ============================================================
# CLINICAL VARIABLES
# ============================================================




LONGITUDINAL_LABS = [
    "ALT",
    "AST",
    "ALB",
    "ALP",
    "BILI",
    "ANC",
    "PLAT",
    "LVEF",
]


BASELINE_CATEGORICAL_COLUMNS = [
    "ECOG",
]




# ============================================================
# REFERENCE VALUES
# ============================================================

ALT_ULN = 40.0
AST_ULN = 40.0
ALP_ULN = 120.0
BILI_ULN = 1.2

STANDARD_DOSE = 3.6

TIME_SINCE_NEVER_VALUE = 9999

DEFAULT_THRESHOLD = 0.50

