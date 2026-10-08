"""EDA definitions derived from the central feature policy."""

from src.ml.feature_selection.policy import (
    predictor_columns,
    numeric_predictor_columns,
    categorical_predictor_columns,
)

from src.utils.constants import PREDICTION_TARGET_COLUMNS


TARGET_COLUMNS = list(PREDICTION_TARGET_COLUMNS)


CLINICAL_CORE_COLUMNS = [
    "AGE",
    "BMI",
    "ECOG",
    "ALT",
    "AST",
    "ALP",
    "BILI",
    "ALB",
    "ANC",
    "PLAT",
    "HGB",
    "LVEF",
    "EXDOSEKG",
    "CUM_DOSE",
    "DOSE_CHANGE",
]




