"""Central feature policy for the ADC toxicity ML experiment."""

from dataclasses import dataclass

import pandas as pd

from src.utils.constants import PREDICTION_TARGET_COLUMNS

from src.utils.config import ML_DATA, DATA_QUALITY_REPORTS


@dataclass(frozen=True)
class FeatureDecision:
    role: str
    use_in_model: bool
    reason: str


# Proposed primary-model feature set.
# Review once and freeze before retraining.
APPROVED_GROUPS = {
    "demographics_baseline": [
        "CYCLE",
        "AGE",
        "SEX",
        "RACE",
        "BMI",
        "ECOG",
        "PRIOR_LINES",
        "PRIOR_ANTHRACYCLINE",
        "LIVER_METS",
        "LUNG_METS",
        "BONE_METS",
        "BRAIN_METS",
        "ALTBL",
        "ASTBL",
        "ALBBL",
        "ALPBL",
        "BILIBL",
        "ANCBL",
        "PLTBL",
        "LVEFBL",
    ],

    "current_measures": [
        "ALB",
        "ALP",
        "ALT",
        "ANC",
        "AST",
        "BILI",
        "HGB",
        "PLAT",
        "LVEF",
    ],

    "history_labs": [
        "ALT_PREV",
        "ALT_CHANGE",
        "ALT_MEAN_3",
        "AST_PREV",
        "AST_CHANGE",
        "AST_MEAN_3",
        "ALB_PREV",
        "ALB_CHANGE",
        "ALB_MEAN_3",
        "ALP_PREV",
        "ALP_CHANGE",
        "BILI_PREV",
        "BILI_CHANGE",
        "ANC_PREV",
        "ANC_CHANGE",
        "ANC_MIN_3",
        "PLAT_PREV",
        "PLAT_CHANGE",
        "PLAT_MIN_3",
        "LVEF_PREV",
        "LVEF_CHANGE",
    ],

    "exposure": [
        "EXDOSEKG",
        "TREATMENT_GIVEN",
        "DOSE_DELAY",
        "CUM_DOSE",
        "PREV_DOSE",
        "DOSE_CHANGE",
        "PREV_DELAY",
        "N_DELAYS",
    ],

    "clinical_transforms": [
        "ALT_ULN",
        "AST_ULN",
        "ALP_ULN",
        "BILI_ULN",
        "LOW_ALB",
        "HIGH_BILI",
        "ALT_GT3ULN",
        "AST_GT3ULN",
    ],

    "toxicity_history": [
        "PREV_ANY_G3",
        "N_ANY_G3",
        "PREV_ANC_G3",
        "N_ANC_G3",
        "PREV_PLT_G3",
        "N_PLT_G3",
        "PREV_LIVER_G3",
        "N_LIVER_G3",
        "PREV_MAX_CTCAE",
        "PREV_N_AE",
    ],
}


APPROVED_PREDICTORS = tuple(
    column
    for group in APPROVED_GROUPS.values()
    for column in group
)

if len(APPROVED_PREDICTORS) != len(set(APPROVED_PREDICTORS)):
    raise ValueError("Duplicate approved predictor")


# Explicit non-model variable categories.

TRACEABILITY = {
    "USUBJID",
    "VISIT",
    "VISIT_DATE",
    "TARGET_CYCLE",
}

ELIGIBILITY = {
    "TARGET_ELIGIBLE",
    "HAS_NEXT_CYCLE",
}

ADMINISTRATIVE = {
    "DSDECOD",
    "DSTERM",
    "DISCONTINUE",
    "COMPLETED",
    "EXDISC",
    "EXDELAY",
    "EXREDUCE",
    "EXREASON",
}

DISEASE_RESPONSE = {
    "RECIST_RESPONSE",
    "RECIST_RESPONSE_STD",
    "PCT_CHANGE_FROM_BASELINE",
    "PD_FLAG",
    "ORR_FLAG",
}

CURRENT_OUTCOMES = {
    "ANY_G3",
    "ANC_G3",
    "PLT_G3",
    "LIVER_G3",
    "CARDIAC_G3",
    "OTHER_G3",
    "MAX_CTCAE",
    "N_AE",
}

REDUNDANT = {
    "EXDOSE",
    "HEIGHT",
    "WEIGHT",
    "BSA",
    "EXDOSELVL",
    "HAS_PREVIOUS_CYCLE",
    "DOSE_PCT_CHANGE",
}

LABEL_CONTEXT_ONLY = {
    "SYMPTOMATIC_CHF",
    "CONFIRMED_DILI",
    "CONFIRMED_NRH",
}

# Generated exploratory features that are not included
# in the proposed primary-model configuration.

NOT_SELECTED = {
    "ALB_MAX_3",
    "ALB_MIN_3",
    "ALB_PCT_CHANGE",
    "ALP_MAX_3",
    "ALP_MEAN_3",
    "ALP_MIN_3",
    "ALP_PCT_CHANGE",
    "ALT_MAX_3",
    "ALT_MIN_3",
    "ALT_PCT_CHANGE",
    "ANC_G3_LAST3",
    "ANC_MAX_3",
    "ANC_MEAN_3",
    "ANC_PCT_CHANGE",
    "ANY_G3_LAST3",
    "AST_MAX_3",
    "AST_MIN_3",
    "AST_PCT_CHANGE",
    "BILI_MAX_3",
    "BILI_MEAN_3",
    "BILI_MIN_3",
    "BILI_PCT_CHANGE",
    "CONSEC_ANC_G3",
    "CONSEC_ANY_G3",
    "CONSEC_LIVER_G3",
    "CONSEC_PLT_G3",
    "EVER_HAD_ANC_G3",
    "EVER_HAD_ANY_G3",
    "EVER_HAD_LIVER_G3",
    "EVER_HAD_PLT_G3",
    "LIVER_G3_LAST3",
    "LVEF_MAX_3",
    "LVEF_MEAN_3",
    "LVEF_MIN_3",
    "LVEF_PCT_CHANGE",
    "PLAT_MAX_3",
    "PLAT_MEAN_3",
    "PLAT_PCT_CHANGE",
    "PLT_G3_LAST3",
    "TIME_SINCE_ANC_G3",
    "TIME_SINCE_ANY_G3",
    "TIME_SINCE_LIVER_G3",
    "TIME_SINCE_PLT_G3",
}


def feature_decision(column: str) -> FeatureDecision:

    if column in APPROVED_PREDICTORS:
        group = next(
            name
            for name, values in APPROVED_GROUPS.items()
            if column in values
        )

        return FeatureDecision(
            role=group,
            use_in_model=True,
            reason="Prespecified research predictor.",
        )

    exclusions = [
        (
            LABEL_CONTEXT_ONLY,
            "label_context",
            "Observed context for the separate label-rule layer.",
        ),
        (
            PREDICTION_TARGET_COLUMNS,
            "target",
            "Prediction outcome.",
        ),
        (
            TRACEABILITY,
            "traceability",
            "Record identification and provenance.",
        ),
        (
            ELIGIBILITY,
            "eligibility",
            "Future outcome availability must not be predictive.",
        ),
        (
            ADMINISTRATIVE,
            "administrative",
            "Administrative/disposition information excluded.",
        ),
        (
            DISEASE_RESPONSE,
            "disease_response",
            "Outside the primary toxicity prediction context.",
        ),
        (
            CURRENT_OUTCOMES,
            "current_outcome",
            "Primary model uses historical toxicity features.",
        ),
        (
            REDUNDANT,
            "redundant",
            "Alternative representation not selected.",
        ),
        (
            NOT_SELECTED,
            "not_selected",
            "Exploratory variable omitted from the primary model.",
        ),
    ]

    for columns, role, reason in exclusions:
        if column in columns:
            return FeatureDecision(role, False, reason)

    if column.endswith("_WAS_MISSING"):
        return FeatureDecision(
            "synthetic_missingness",
            False,
            "Artificial missingness indicator excluded.",
        )

    return FeatureDecision(
        "unreviewed",
        False,
        "Novel column requires explicit review.",
    )


def validate_feature_policy(df: pd.DataFrame) -> None:

    if df.columns.duplicated().any():
        raise ValueError("Duplicate dataframe column names.")

    unreviewed = [
        col
        for col in df.columns
        if feature_decision(col).role == "unreviewed"
    ]

    missing_approved = [
        col
        for col in APPROVED_PREDICTORS
        if col not in df.columns
    ]

    if unreviewed or missing_approved:
        raise ValueError(
            "Feature contract violation.\n"
            f"Unreviewed: {unreviewed}\n"
            f"Missing approved: {missing_approved}"
        )


def predictor_columns(df: pd.DataFrame) -> list[str]:
    validate_feature_policy(df)
    return list(APPROVED_PREDICTORS)


def numeric_predictor_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in predictor_columns(df)
        if pd.api.types.is_numeric_dtype(df[col])
    ]


def categorical_predictor_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in predictor_columns(df)
        if not pd.api.types.is_numeric_dtype(df[col])
    ]


def build_feature_policy_report(
    df: pd.DataFrame,
) -> pd.DataFrame:

    validate_feature_policy(df)

    records = []

    for column in df.columns:
        decision = feature_decision(column)

        records.append({
            "VARIABLE": column,
            "DTYPE": str(df[column].dtype),
            "ROLE": decision.role,
            "USE_IN_MODEL": decision.use_in_model,
            "REASON": decision.reason,
        })

    return pd.DataFrame(records)


def save_feature_policy_report() -> None:


    df = pd.read_csv(ML_DATA / "train_features.csv")

    report = build_feature_policy_report(df)

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = DATA_QUALITY_REPORTS / "feature_policy.csv"

    report.to_csv(destination, index=False)

    print(
        f"Approved {len(APPROVED_PREDICTORS)} predictors. "
        f"Report: {destination}"
    )


if __name__ == "__main__":
    save_feature_policy_report()




