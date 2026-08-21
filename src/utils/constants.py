LAB_COLUMNS = [
    "ALT",
    "AST",
    "ALB",
    "ALP",
    "BILI",
    "ANC",
    "PLAT",
    
]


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

MISSINGNESS_CONFIG = {
    "ALT": 0.03,
    "AST": 0.03,
    "ALB": 0.03,
    "ANC": 0.02,
    "PLAT": 0.02,
    "ECOG": 0.05,
}



longitudinal = [

        "ALT",

        "AST",

        "ALB",

        "ANC",

        "PLAT",

        "LVEF"

    ]



required = [

        "ALT",

        "AST",

        "ALB",

        "ANC",

        "PLAT",

        "LVEF",

        "ECOG"

    ]


LONGITUDINAL_LABS = [

        "ALT",

        "AST",

        "ALB",

        "ALP",

        "BILI",

        "ANC",

        "PLAT",

        "LVEF"

    ]


#
# Upper Limits of Normal (ULN)
#

ALT_ULN = 40.0
AST_ULN = 40.0
ALP_ULN = 120.0
BILI_ULN = 1.2

STANDARD_DOSE = 3.6

CURRENT_TOXICITY_COLUMNS = [

    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
    

]

TOXICITY_COLUMNS = [
    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
    "CARDIAC_G3",
    "OTHER_G3",
]



PREDICTION_TARGET_COLUMNS = [

    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
   
]
TRAINABLE_TARGETS = [

    "NEXT_ANY_G3",

    "NEXT_ANC_G3",

    "NEXT_PLT_G3",

    "NEXT_LIVER_G3",

]

ID_COLUMNS = ["USUBJID"]



# ============================================================
# Previous-cycle features
# ============================================================

PREVIOUS_COLUMNS = [

    "ALT",

    "AST",

    "ALB",

    "ALP",

    "BILI",

    "ANC",

    "PLAT",

    "LVEF",

    "EXDOSE",

    "CUM_DOSE",

]
# ============================================================
# Change features
# ============================================================

CHANGE_FEATURES = [

    "ALT",

    "AST",

    "ALB",

    "ALP",

    "BILI",

    "ANC",

    "PLAT",

    "LVEF",

    

]

# ============================================================
# Time since toxicity
# ============================================================

TIME_SINCE_COLUMNS = {

    "TIME_SINCE_ANY_G3": "EVER_HAD_ANY_G3",

    "TIME_SINCE_ANC_G3": "EVER_HAD_ANC_G3",

    "TIME_SINCE_PLT_G3": "EVER_HAD_PLT_G3",

    "TIME_SINCE_LIVER_G3": "EVER_HAD_LIVER_G3",

}


TIME_SINCE_NEVER_VALUE = 9999
DEFAULT_THRESHOLD = 0.50