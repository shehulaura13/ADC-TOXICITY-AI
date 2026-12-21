from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import (
    MODEL_DIR,
    MODEL_VERSION,
    REPORTS_DIR,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
    LONGITUDINAL_LABS,
    ALT_ULN,
    AST_ULN,
    BILI_ULN,
)

from src.ml.imputation.imputation import (
    impute_split,
)

from src.ml.training.fold_pipeline import (
    engineer_features,
)

from src.ml.training.preprocessing import (
    prepare_clinical_features,
)

from src.ml.training.frozen_preparation import (
    load_fallback_values,
)

from src.ml.risk.types import (
    ClinicalContext,
    EndpointPrediction,
)

from src.ml.risk.risk_policy import (
    assess_endpoint,
    determine_overall_risk,
    determine_review_status,
)

from src.ml.fda.decision_engine import (
    build_label_decision,
    label_decision_to_dict,
)

from src.ml.fda.types import (
    LabelContext,
)


TARGETS = tuple(
    PREDICTION_TARGET_COLUMNS
)

COPILOT_VERSION = "v1.3.0"
CONFORMAL_CONFIDENCE = 0.90
DEFAULT_INDICATION = "MBC"


# ============================================================
# CONFORMAL DECODING
# ============================================================

def decode_conformal_set(
    prediction_set,
) -> tuple[tuple[int, ...], str]:

    values = np.asarray(
        prediction_set,
        dtype=bool,
    ).reshape(-1)

    included = (
        np.flatnonzero(values)
        .astype(int)
        .tolist()
    )

    if included == []:
        return (), "EMPTY_SET"

    if included == [0]:
        return (0,), "CERTAIN_NEGATIVE"

    if included == [1]:
        return (1,), "CERTAIN_POSITIVE"

    if included == [0, 1]:
        return (0, 1), "AMBIGUOUS"

    raise ValueError(
        f"Unexpected conformal prediction set: "
        f"{included}"
    )


# ============================================================
# ONE FROZEN ENDPOINT
# ============================================================

class FrozenEndpointRunner:
    """
    Inference-only wrapper around one frozen v1.3.0 endpoint.

    Nothing is fitted here.
    """

    def __init__(
        self,
        target: str,
    ):

        if target not in TARGETS:
            raise ValueError(
                f"Unsupported target: {target}"
            )

        self.target = target

        self.model_dir = (
            MODEL_DIR
            / MODEL_VERSION
            / target
            / "xgboost"
        )

        required = (
            "model.joblib",
            "preprocessor.joblib",
            "calibrator.joblib",
            "threshold.joblib",
            "conformal.joblib",
            "clinical_imputation.json",
            "source_feature_names.csv",
            "processed_feature_names.csv",
            "metadata.json",
        )

        missing = [
            filename
            for filename in required
            if not (
                self.model_dir
                / filename
            ).exists()
        ]

        if missing:
            raise FileNotFoundError(
                f"{target}: missing artifacts: "
                f"{missing}"
            )

        # ----------------------------------------------------
        # Frozen artifacts
        # ----------------------------------------------------

        self.model = joblib.load(
            self.model_dir
            / "model.joblib"
        )

        self.preprocessor = joblib.load(
            self.model_dir
            / "preprocessor.joblib"
        )

        self.calibrator = joblib.load(
            self.model_dir
            / "calibrator.joblib"
        )

        self.threshold = float(
            joblib.load(
                self.model_dir
                / "threshold.joblib"
            )
        )

        self.conformal = joblib.load(
            self.model_dir
            / "conformal.joblib"
        )

        self.fallback_values = (
            load_fallback_values(
                self.model_dir
            )
        )

        self.source_features = (
            pd.read_csv(
                self.model_dir
                / "source_feature_names.csv"
            )["feature"]
            .tolist()
        )

        self.processed_features = (
            pd.read_csv(
                self.model_dir
                / "processed_feature_names.csv"
            )["feature"]
            .tolist()
        )

        with open(
            self.model_dir
            / "metadata.json",
            "r",
            encoding="utf-8",
        ) as file:

            self.metadata = (
                json.load(file)
            )

        # ----------------------------------------------------
        # Artifact safety checks
        # ----------------------------------------------------

        if (
            self.metadata.get("version")
            != MODEL_VERSION
        ):
            raise ValueError(
                f"{target}: metadata version "
                f"{self.metadata.get('version')} "
                f"!= {MODEL_VERSION}"
            )

        if not hasattr(
            self.model,
            "predict_proba",
        ):
            raise ValueError(
                f"{target}: model has no "
                "predict_proba()."
            )

        if not hasattr(
            self.calibrator,
            "predict_proba",
        ):
            raise ValueError(
                f"{target}: calibrator has no "
                "predict_proba()."
            )

        if not hasattr(
            self.conformal,
            "predict_set",
        ):
            raise ValueError(
                f"{target}: conformal object has "
                "no predict_set()."
            )

    # ========================================================
    # PREPARE PATIENT HISTORY
    # ========================================================

    def prepare_history(
        self,
        patient_history: pd.DataFrame,
    ):

        if patient_history.empty:
            raise ValueError(
                "Patient history is empty."
            )

        if "USUBJID" not in (
            patient_history.columns
        ):
            raise ValueError(
                "Patient history must contain USUBJID."
            )

        if "CYCLE" not in (
            patient_history.columns
        ):
            raise ValueError(
                "Patient history must contain CYCLE."
            )

        if (
            patient_history[
                "USUBJID"
            ].nunique()
            != 1
        ):
            raise ValueError(
                "Expected history for exactly "
                "one patient."
            )

        history = (
            patient_history
            .sort_values(
                "CYCLE"
            )
            .reset_index(
                drop=True
            )
            .copy()
        )

        if history[
            "CYCLE"
        ].duplicated().any():
            raise ValueError(
                "Duplicate cycles detected in "
                "patient history."
            )

        # ----------------------------------------------------
        # Apply final TRAIN-fitted clinical imputation
        # ----------------------------------------------------

        imputed = impute_split(
            history,
            self.fallback_values,
        )

        # ----------------------------------------------------
        # Deterministic temporal/clinical feature engineering
        # ----------------------------------------------------

        features = engineer_features(
            imputed
        )

        # Latest row = current prediction point.
        latest = (
            features
            .tail(1)
            .copy()
        )

        # ----------------------------------------------------
        # Central feature policy
        # ----------------------------------------------------

        X = prepare_clinical_features(
            latest,
            dataset_name=(
                "RISK_COPILOT"
            ),
        )

        if (
            X.columns.tolist()
            != self.source_features
        ):
            raise ValueError(
                f"{self.target}: source feature "
                "schema mismatch."
            )

        X_processed = (
            self.preprocessor
            .transform(X)
        )

        if (
            X_processed.shape[1]
            != len(
                self.processed_features
            )
        ):
            raise ValueError(
                f"{self.target}: processed "
                "feature count mismatch."
            )

        return (
            latest,
            X,
            X_processed,
        )

    # ========================================================
    # PREDICT ONE CURRENT PATIENT STATE
    # ========================================================

    def predict(
        self,
        patient_history: pd.DataFrame,
    ) -> EndpointPrediction:

        (
            latest,
            _,
            X_processed,
        ) = self.prepare_history(
            patient_history
        )

        raw_probability = float(
            self.model
            .predict_proba(
                X_processed
            )[0, 1]
        )

        final_probability = float(
            self.calibrator
            .predict_proba(
                X_processed
            )[0, 1]
        )

        predicted_class = int(
            final_probability
            >= self.threshold
        )

        (
            _,
            prediction_sets,
        ) = self.conformal.predict_set(
            X_processed
        )

        sets = np.asarray(
            prediction_sets,
            dtype=bool,
        )

        if sets.ndim == 3:
            one_set = (
                sets[0, :, 0]
            )

        elif sets.ndim == 2:
            one_set = (
                sets[0]
            )

        else:
            raise ValueError(
                f"{self.target}: unexpected "
                "conformal shape "
                f"{sets.shape}"
            )

        (
            conformal_set,
            uncertainty_state,
        ) = decode_conformal_set(
            one_set
        )

        return EndpointPrediction(
            endpoint=self.target,

            raw_probability=(
                raw_probability
            ),

            calibrated_probability=(
                final_probability
            ),

            threshold=(
                self.threshold
            ),

            predicted_class=(
                predicted_class
            ),

            conformal_set=(
                conformal_set
            ),

            uncertainty_state=(
                uncertainty_state
            ),

            model_version=(
                MODEL_VERSION
            ),

            conformal_version=(
                MODEL_VERSION
            ),

            coverage_target=(
                CONFORMAL_CONFIDENCE
            ),
        )


# ============================================================
# CLINICAL CONTEXT HELPERS
# ============================================================

def _num(
    row: pd.DataFrame,
    *names: str,
) -> float | None:

    for name in names:

        if name not in row.columns:
            continue

        value = pd.to_numeric(
            row.iloc[0][name],
            errors="coerce",
        )

        if pd.notna(value):
            return float(value)

    return None


def _bool_value(
    row: pd.DataFrame,
    *names: str,
) -> bool | None:

    for name in names:

        if (
            name not in row.columns
            or pd.isna(
                row.iloc[0][name]
            )
        ):
            continue

        value = (
            row.iloc[0][name]
        )

        if isinstance(
            value,
            str,
        ):

            normalized = (
                value
                .strip()
                .lower()
            )

            if normalized in {
                "1",
                "true",
                "yes",
                "y",
            }:
                return True

            if normalized in {
                "0",
                "false",
                "no",
                "n",
            }:
                return False

        return bool(
            value
        )

    return None


def build_clinical_context(
    current_row: pd.DataFrame,
) -> ClinicalContext:

    if len(current_row) != 1:
        raise ValueError(
            "Clinical context expects "
            "one current row."
        )

    cycle_value = _num(
        current_row,
        "CYCLE",
    )

    if cycle_value is None:
        raise ValueError(
            "CYCLE is required."
        )

    flags: list[str] = []

    important_columns = [
        "PLAT",
        "ANC",
        "ALT",
        "AST",
        "BILI",
        "LVEF",
    ]

    missing = [
        column
        for column
        in important_columns
        if (
            column in current_row.columns
            and pd.isna(
                current_row.iloc[0][
                    column
                ]
            )
        )
    ]

    if missing:
        flags.append(
            "MISSING_CLINICAL_VALUES:"
            + ",".join(
                missing
            )
        )

    previous_n_ae = _num(
        current_row,
        "PREV_N_AE",
    )

    return ClinicalContext(
        cycle=int(
            cycle_value
        ),

        treatment_given=(
            _bool_value(
                current_row,
                "TREATMENT_GIVEN",
            )
        ),

        dose_delay=(
            _bool_value(
                current_row,
                "DOSE_DELAY",
            )
        ),

        dose_intensity=(
            _num(
                current_row,
                "EXDOSEKG",
            )
        ),

        cumulative_dose=(
            _num(
                current_row,
                "CUM_DOSE",
            )
        ),

        current_anc=(
            _num(
                current_row,
                "ANC",
            )
        ),

        current_platelets=(
            _num(
                current_row,
                "PLAT",
            )
        ),

        current_alt=(
            _num(
                current_row,
                "ALT",
            )
        ),

        current_ast=(
            _num(
                current_row,
                "AST",
            )
        ),

        current_bilirubin=(
            _num(
                current_row,
                "BILI",
            )
        ),

        previous_max_ctcae=(
            _num(
                current_row,
                "PREV_MAX_CTCAE",
            )
        ),

        previous_n_ae=(
            None
            if previous_n_ae is None
            else int(
                previous_n_ae
            )
        ),

        data_quality_flags=(
            tuple(flags)
        ),
    )


# ============================================================
# FDA LABEL CONTEXT
# ============================================================

def build_label_context(
    current_row: pd.DataFrame,
    clinical: ClinicalContext,
    indication: str = DEFAULT_INDICATION,
) -> LabelContext:

    platelet = (
        clinical.current_platelets
    )

    # Input platelet values use 10^9/L.
    # Label rules use counts/mm^3.
    platelet_count = (
        None
        if platelet is None
        else (
            platelet * 1000.0
        )
    )

    return LabelContext(
        cycle=(
            clinical.cycle
        ),

        platelet_count=(
            platelet_count
        ),

        anc=(
            clinical.current_anc
        ),

        ast=(
            clinical.current_ast
        ),

        alt=(
            clinical.current_alt
        ),

        total_bilirubin=(
            clinical.current_bilirubin
        ),

        ast_uln_multiple=(
            _num(
                current_row,
                "AST_ULN",
            )
        ),

        alt_uln_multiple=(
            _num(
                current_row,
                "ALT_ULN",
            )
        ),

        bilirubin_uln_multiple=(
            _num(
                current_row,
                "BILI_ULN",
            )
        ),

        lvef=(
            _num(
                current_row,
                "LVEF",
            )
        ),

        baseline_lvef=(
            _num(
                current_row,
                "LVEFBL",
            )
        ),

        symptomatic_chf=(
            _bool_value(
                current_row,
                "SYMPTOMATIC_CHF",
            )
        ),

        confirmed_dili=(
            _bool_value(
                current_row,
                "CONFIRMED_DILI",
            )
        ),

        confirmed_nrh=(
            _bool_value(
                current_row,
                "CONFIRMED_NRH",
            )
        ),

        indication=(
            indication
        ),
    )


# ============================================================
# RISK COPILOT ENGINE
# ============================================================

class RiskCopilotEngine:
    """
    Frozen v1.3.0 research Risk Copilot.

    Uses:
        frozen ML endpoints
        calibrated probabilities
        frozen thresholds
        conformal uncertainty
        risk policy
        FDA label-rule layer

    No training or treatment execution occurs here.
    """

    def __init__(
        self,
        indication: str = (
            DEFAULT_INDICATION
        ),
    ):

        self.indication = (
            indication
        )

        self.runners = {
            target:
                FrozenEndpointRunner(
                    target
                )
            for target
            in TARGETS
        }

    def assess_history(
        self,
        patient_history: pd.DataFrame,
        *,
        patient_id: str | None = None,
        include_shap: bool = False,
    ) -> dict[str, Any]:

        if patient_history.empty:
            raise ValueError(
                "Patient history is empty."
            )

        if (
            patient_history[
                "USUBJID"
            ].nunique()
            != 1
        ):
            raise ValueError(
                "Risk Copilot expects "
                "one patient history."
            )

        history = (
            patient_history
            .sort_values(
                "CYCLE"
            )
            .reset_index(
                drop=True
            )
            .copy()
        )

        patient_id = (
            patient_id
            or str(
                history.iloc[-1][
                    "USUBJID"
                ]
            )
        )

        # All endpoint runners use the same current history.
        predictions = tuple(
            self.runners[
                target
            ].predict(
                history
            )
            for target
            in TARGETS
        )

        # Use engineered latest row for historical summaries.
        # Restore actual current observations for the rule layer.
        latest, _, _ = (
            self.runners[
                TARGETS[0]
            ].prepare_history(
                history
            )
        )

        for column in LONGITUDINAL_LABS:
            latest[column] = history.iloc[-1][column]

        # Ratios for label evaluation must also reflect observed labs.
        latest["ALT_ULN"] = latest["ALT"] / ALT_ULN
        latest["AST_ULN"] = latest["AST"] / AST_ULN
        latest["BILI_ULN"] = latest["BILI"] / BILI_ULN

        clinical_context = build_clinical_context(latest)

        endpoint_assessments = [
            assess_endpoint(
                prediction
            )
            for prediction
            in predictions
        ]

        overall_risk = (
            determine_overall_risk(
                endpoint_assessments
            )
        )

        review_status = (
            determine_review_status(
                overall_risk,
                endpoint_assessments,
                clinical_context
                .data_quality_flags,
            )
        )

        # ----------------------------------------------------
        # FDA label-rule layer
        # ----------------------------------------------------

        label_context = (
            build_label_context(
                latest,
                clinical_context,
                self.indication,
            )
        )

        label_decision = (
            build_label_decision(
                label_context
            )
        )

        label_dict = (
            label_decision_to_dict(
                label_decision
            )
        )

        if "DISCONTINUE" in label_decision.actions_requiring_review:
            review_status = "REVIEW_REQUIRED"
        elif (
            label_decision
            .human_review_required
            and review_status
            == "ROUTINE_REVIEW"
        ):
            review_status = (
                "REVIEW_RECOMMENDED"
            )

        # ----------------------------------------------------
        # Human-readable signals
        # ----------------------------------------------------

        signals: list[str] = []

        for (
            assessment,
            prediction,
        ) in zip(
            endpoint_assessments,
            predictions,
        ):

            if (
                assessment.status
                == "POSITIVE"
            ):

                signals.append(
                    f"{prediction.endpoint}: "
                    "positive model signal; "
                    f"final probability "
                    f"{prediction.calibrated_probability:.4f} "
                    f">= threshold "
                    f"{prediction.threshold:.4f}."
                )

            elif (
                assessment.status
                == "UNCERTAIN"
            ):

                signals.append(
                    f"{prediction.endpoint}: "
                    "conformal prediction is "
                    f"ambiguous at "
                    f"{prediction.coverage_target:.0%} "
                    "target coverage."
                )

            elif (
                assessment.status
                == "UNAVAILABLE"
            ):

                signals.append(
                    f"{prediction.endpoint}: "
                    "conformal output is empty "
                    "or internally inconsistent; "
                    "human review required."
                )

        if (
            label_decision
            .human_review_required
        ):

            signals.append(
                "FDA-label rule layer "
                "requires human review."
            )

        result = {
            "patient_id":
                patient_id,

            "cycle":
                clinical_context.cycle,

            "model_version":
                MODEL_VERSION,

            "copilot_version":
                COPILOT_VERSION,

            "overall_risk_level":
                overall_risk,

            "review_status":
                review_status,

            "endpoint_predictions": [
                asdict(
                    prediction
                )
                for prediction
                in predictions
            ],

            "endpoint_assessments": [
                asdict(
                    assessment
                )
                for assessment
                in endpoint_assessments
            ],

            "uncertainty_summary": {
                prediction.endpoint:
                    prediction
                    .uncertainty_state
                for prediction
                in predictions
            },

            "risk_signals":
                signals,

            "clinical_context":
                asdict(
                    clinical_context
                ),

            "fda_label_decision":
                label_dict,

            "data_quality_flags":
                list(
                    clinical_context
                    .data_quality_flags
                ),

            "limitations": [
                (
                    "Models were trained and evaluated "
                    "on simulated clinical data."
                ),
                (
                    "Performance must not be interpreted "
                    "as expected real-patient performance."
                ),
                (
                    "Rare endpoint estimates, especially "
                    "ANC toxicity, are based on few "
                    "positive patients/events."
                ),
                (
                    "Conformal guarantees are approximate "
                    "in this longitudinal repeated-measures "
                    "setting."
                ),
                (
                    "Model attribution does not establish "
                    "causality."
                ),
                (
                    "FDA label rules are simplified "
                    "research representations and do not "
                    "replace complete prescribing "
                    "information."
                ),
            ],

            "intended_use": (
                "Research and demonstration only; "
                "not for clinical decision making."
            ),

            "clinical_action_taken":
                False,
        }

        if include_shap:

            from src.ml.risk.patient_shap import (
                explain_history,
            )

            result[
                "patient_shap"
            ] = {
                target:
                    explain_history(
                        patient_history=history,
                        target=target,
                        runner=(
                            self.runners[
                                target
                            ]
                        ),
                        save_plot=False,
                    )
                for target
                in TARGETS
            }

        return result


# ============================================================
# SAVE ASSESSMENT
# ============================================================

def save_assessment(
    result: dict[str, Any],
    path: Path | None = None,
) -> Path:

    if path is None:

        path = (
            REPORTS_DIR
            / "risk_copilot"
            / (
                f"{result['patient_id']}"
                f"_cycle_"
                f"{result['cycle']}.json"
            )
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            result,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return path

