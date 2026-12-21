from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

MODEL_VERSION = "v1.3.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# DATA
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

SDTM_DATA = DATA_DIR / "sdtm"
ADAM_DATA = DATA_DIR / "adam"
ML_DATA = DATA_DIR / "ml"


# ============================================================
# MODELS
# ============================================================

MODEL_DIR = PROJECT_ROOT / "models"

CURRENT_MODEL_DIR = (
    MODEL_DIR / MODEL_VERSION
)


# ============================================================
# REPORTS
# ============================================================

REPORTS_DIR = PROJECT_ROOT / "reports"

DATA_QUALITY_REPORTS = (
    REPORTS_DIR / "data_quality"
)

EDA_REPORTS = REPORTS_DIR / "eda"
EDA_FIGURES = EDA_REPORTS / "figures"
EDA_TABLES = EDA_REPORTS / "tables"

TRAINING_REPORTS = REPORTS_DIR / "training"

PREPROCESSING_REPORTS = (
    REPORTS_DIR / "preprocessing"
)

FEATURE_IMPORTANCE_REPORTS = (
    REPORTS_DIR / "feature_importance"
)

FEATURE_IMPORTANCE_PLOTS = (
    REPORTS_DIR / "feature_importance_plots"
)

SHAP_REPORTS = REPORTS_DIR / "shap"

CALIBRATION_REPORTS = (
    REPORTS_DIR / "calibration"
)

THRESHOLD_REPORTS = (
    REPORTS_DIR / "threshold"
)

ERROR_ANALYSIS_REPORTS = (
    REPORTS_DIR / "error_analysis"
)

SUBGROUP_REPORTS = (
    REPORTS_DIR / "subgroup_analysis"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42





# ============================================================
# Study Information
# ============================================================

STUDYID = "KADCYLA_SIM01"
STUDY_NAME = "Kadcyla Virtual Clinical Trial"
SITEID = "101"

# ============================================================
# Exposure Information
# ============================================================


EXTRT = "Trastuzumab Emtansine"
EXDOSU = "mg"
EXDOSFRQ = "Q3W"
EXROUTE = "INTRAVENOUS"

# ============================================================
# Treatment Arm
# ============================================================

ARMCD = "KADCYLA"

ARM = "Kadcyla 3.6 mg/kg"

# ============================================================
# SDTM Domains
# ============================================================

DOMAIN_DM = "DM"

DOMAIN_LB = "LB"

DOMAIN_EX = "EX"

DOMAIN_AE = "AE"

DOMAIN_VS = "VS"

DOMAIN_EG = "EG"

DOMAIN_TR = "TR"

DOMAIN_RS = "RS"

DOMAIN_DS = "DS"

DOMAIN_MH = "MH"

DATE_FORMAT = "%Y-%m-%d"
