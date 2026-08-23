
from pathlib import Path

MODEL_VERSION = "v1.1.0"

# Previous frozen model package.
# v1.1.0 adds conformal uncertainty around the v1.0.0 model.
BASE_MODEL_VERSION = "v1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_DIR = PROJECT_ROOT/"data"
SDTM_DATA = DATA_DIR/"sdtm"
ADAM_DATA = DATA_DIR/"adam"
ML_DATA = DATA_DIR/"ml"
MODEL_DIR = PROJECT_ROOT / "models"
CURRENT_MODEL_DIR = MODEL_DIR / MODEL_VERSION

REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_REPORTS = REPORTS_DIR / "eda"
EDA_FIGURES = EDA_REPORTS / "figures"
EDA_TABLES = EDA_REPORTS / "tables"
TRAINING_REPORTS = REPORTS_DIR / "training"
FEATURE_VALIDATION_REPORTS = TRAINING_REPORTS / "feature_validation"
PREPROCESSING_REPORTS = REPORTS_DIR / "preprocessing"
FEATURE_IMPORTANCE_REPORTS = REPORTS_DIR / "feature_importance"
FEATURE_IMPORTANCE_PLOTS = REPORTS_DIR / "feature_importance_plots"
SHAP_REPORTS = REPORTS_DIR / "shap"
CALIBRATION_REPORTS = REPORTS_DIR / "calibration"
THRESHOLD_REPORTS = REPORTS_DIR / "threshold"
ERROR_ANALYSIS_REPORTS = (
    REPORTS_DIR /
    "error_analysis"
)
SUBGROUP_REPORTS = (
    REPORTS_DIR /
    "subgroup_analysis"
)



for directory in [
    DATA_DIR,
    SDTM_DATA,
    ADAM_DATA,
    ML_DATA,
    MODEL_DIR,
    CURRENT_MODEL_DIR,
    REPORTS_DIR,
    EDA_REPORTS,
    EDA_FIGURES,
    EDA_TABLES,
    TRAINING_REPORTS,
    FEATURE_VALIDATION_REPORTS,
    PREPROCESSING_REPORTS,
    FEATURE_IMPORTANCE_REPORTS,
    FEATURE_IMPORTANCE_PLOTS,
    SHAP_REPORTS,
    ERROR_ANALYSIS_REPORTS,
    SUBGROUP_REPORTS,
]:
    directory.mkdir(parents=True, exist_ok=True)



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
