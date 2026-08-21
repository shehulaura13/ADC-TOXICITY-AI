"""
EDA feature scope.

Defines which columns are excluded from predictor-oriented EDA
because they are targets, administrative variables, unsupported
endpoints, identifiers, or current-cycle outcomes that are not part
of the primary V1 predictor set.
"""

# ============================================================
# TARGETS
# ============================================================

TARGET_COLUMNS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


# ============================================================
# IDENTIFIERS
# ============================================================

ID_COLUMNS = [
    "USUBJID",
]


# ============================================================
# ADMINISTRATIVE VARIABLES
# ============================================================

ADMINISTRATIVE_COLUMNS = [
    "DSDECOD",
    "DSTERM",
    "DISCONTINUE",
    "COMPLETED",
]


# ============================================================
# UNSUPPORTED / STRUCTURALLY EXCLUDED ENDPOINTS
# ============================================================

UNSUPPORTED_ENDPOINT_COLUMNS = [
    "CARDIAC_G3",
    "OTHER_G3",
    "NEXT_CARDIAC_G3",
    "NEXT_OTHER_G3",
]


# ============================================================
# CURRENT-CYCLE TOXICITY
#
# We keep these in the dataset for provenance and analysis,
# but do NOT consider them predictors for V1.
# ============================================================

CURRENT_TOXICITY_COLUMNS = [
    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
]


# ============================================================
# UNSUPPORTED CARDIAC / OTHER TOXICITY HISTORY
# ============================================================

UNSUPPORTED_HISTORY_COLUMNS = [
    "TIME_SINCE_CARDIAC_G3",
    "TIME_SINCE_OTHER_G3",
    "PREV_CARDIAC_G3",
    "PREV_OTHER_G3",
    "CONSEC_CARDIAC_G3",
    "CONSEC_OTHER_G3",
    "N_CARDIAC_G3",
    "N_OTHER_G3",
    "CARDIAC_G3_LAST3",
    "OTHER_G3_LAST3",
]


# ============================================================
# DISEASE / TREATMENT-DISCONTINUATION VARIABLES
#
# PD_FLAG and EXDISC are excluded from V1 predictor analysis.
#
# RECIST_RESPONSE and PCT_CHANGE_FROM_BASELINE are intentionally
# NOT excluded. They are candidate time-available clinical
# predictors and will be reviewed during feature selection.
# ============================================================

DISEASE_DECISION_EXCLUSIONS = [
    "PD_FLAG",
    "EXDISC",
]


# ============================================================
# ALL EXCLUDED FROM PREDICTOR EDA
# ============================================================

EXCLUDED_FROM_PREDICTOR_EDA = sorted(
    set(
        TARGET_COLUMNS
        + ID_COLUMNS
        + ADMINISTRATIVE_COLUMNS
        + UNSUPPORTED_ENDPOINT_COLUMNS
        + CURRENT_TOXICITY_COLUMNS
        + UNSUPPORTED_HISTORY_COLUMNS
        + DISEASE_DECISION_EXCLUSIONS
    )
)


# ============================================================
# NUMERIC CLINICAL CORE
#
# These are guaranteed to receive dedicated clinical summaries
# and plots if present.
# ============================================================

CLINICAL_CORE_COLUMNS = [
    "AGE",
    "BMI",
    "HEIGHT",
    "WEIGHT",
    "BSA",
    "ALT",
    "AST",
    "ALP",
    "BILI",
    "ALB",
    "ANC",
    "PLAT",
    "LVEF",
    "CUM_DOSE",
    "EXDOSE",
    "EXDOSEKG",
    "DOSE_INTENSITY",
    "DOSE_CHANGE",
    "DOSE_PCT_CHANGE",
]


def predictor_columns(df):
    """
    Return columns eligible for predictor-oriented EDA.

    No actual deletion is performed. The returned list simply
    defines the predictor analysis scope.
    """

    excluded = set(EXCLUDED_FROM_PREDICTOR_EDA)

    return [
        col
        for col in df.columns
        if col not in excluded
    ]


def numeric_predictor_columns(df):
    """
    Numeric columns eligible for predictor-oriented EDA.
    """

    candidates = predictor_columns(df)

    return [
        col
        for col in candidates
        if df[col].dtype.kind in "biufc"
    ]


def categorical_predictor_columns(df):
    """
    Non-numeric columns eligible for predictor-oriented EDA.
    """

    candidates = predictor_columns(df)

    return [
        col
        for col in candidates
        if df[col].dtype.kind not in "biufc"
    ]

