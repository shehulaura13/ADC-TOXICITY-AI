from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import ML_DATA, MODEL_DIR, MODEL_VERSION, REPORTS_DIR
from src.ml.training.preprocessing import split_features_target, prepare_clinical_features
from src.ml.risk.types import ClinicalContext, EndpointPrediction, RiskAssessment
from src.ml.risk.risk_policy import assess_endpoint, determine_overall_risk, determine_review_status
from src.ml.fda.decision_engine import build_label_decision, label_decision_to_dict
from src.ml.fda.types import LabelContext

TARGETS = (
    "NEXT_ANY_G3", "NEXT_ANC_G3", "NEXT_PLT_G3", "NEXT_LIVER_G3"
)
COPILOT_VERSION = "v1.0.0"
CONFORMAL_CONFIDENCE = 0.90
DEFAULT_INDICATION = "MBC"


class FrozenEndpointRunner:
    """Inference-only wrapper around one frozen v1.2.0 endpoint package."""

    def __init__(self, target: str):
        if target not in TARGETS:
            raise ValueError(f"Unsupported target: {target}")
        self.target = target
        self.model_dir = MODEL_DIR / MODEL_VERSION / target / "xgboost"
        required = (
            "model.joblib", "preprocessor.joblib", "calibrator.joblib",
            "threshold.joblib", "conformal.joblib", "metadata.json",
        )
        missing = [f for f in required if not (self.model_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"{target}: missing artifacts: {missing}")

        self.model = joblib.load(self.model_dir / "model.joblib")
        self.preprocessor = joblib.load(self.model_dir / "preprocessor.joblib")
        self.calibrator = joblib.load(self.model_dir / "calibrator.joblib")
        threshold_artifact = joblib.load(self.model_dir / "threshold.joblib")
        self.threshold = float(threshold_artifact["threshold"])
        self.conformal = joblib.load(self.model_dir / "conformal.joblib")
        with open(self.model_dir / "metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if self.metadata.get("version") != MODEL_VERSION:
            raise AssertionError(
                f"{target}: metadata version {self.metadata.get('version')} != {MODEL_VERSION}"
            )
        if not hasattr(self.model, "predict_proba"):
            raise AssertionError(f"{target}: model has no predict_proba")
        if not hasattr(self.conformal, "predict_set"):
            raise AssertionError(f"{target}: conformal artifact has no predict_set")

    def prepare(self, row: pd.DataFrame):
        if len(row) != 1:
            raise ValueError("Risk Copilot expects exactly one patient-cycle row.")
        if "CYCLE" not in row.columns:
            raise ValueError("Patient-cycle input must contain CYCLE.")

        work = row.copy()
        # Inference rows normally do not contain outcome columns. The existing
        # training splitter requires the requested target only to create y, while
        # it removes ALL NEXT_* columns from X. Dummy zeros are never used by X.
        for target in TARGETS:
            if target not in work.columns:
                work[target] = 0

        X, _ = split_features_target(work, self.target)
        X = prepare_clinical_features(X, dataset_name="RISK_COPILOT")
        X_processed = self.preprocessor.transform(X)
        return X, X_processed

    @staticmethod
    def _decode_set(y_pred_set: np.ndarray) -> tuple[tuple[int, ...], str]:
        """
        Decode a binary conformal prediction-set output.

        The conformal predictor returns a boolean array whose final
        dimension corresponds to classes [0, 1].

        Empty set is treated as a conservative negative state in this
        project and represented explicitly as (0,) so that the public
        EndpointPrediction contract never contains an empty set.
        """
        sets = np.asarray(y_pred_set, dtype=bool)

        if sets.ndim == 3:
            sets = sets[:, :, 0]

        if sets.ndim != 2 or sets.shape[1] != 2:
            raise ValueError(
                f"Unexpected conformal prediction-set shape: {sets.shape}"
            )

        included = np.flatnonzero(sets[0]).astype(int).tolist()

        if included not in ([0], [1], [0, 1]):
            print(
                "INVALID CONFORMAL SET:",
                sets.tolist(),
                "shape=",
                sets.shape,
            )


        # IMPORTANT:
        # Do not return () because EndpointPrediction requires a
        # non-empty conformal_set.
        if included == []:
            return tuple(), "EMPTY_SET"

        if included == [0]:
            return (0,), "CERTAIN_NEGATIVE"

        if included == [1]:
            return (1,), "CERTAIN_POSITIVE"

        if included == [0, 1]:
            return (0, 1), "AMBIGUOUS"

        raise ValueError(
            f"Invalid conformal prediction set: {included}"
        )



    def predict_batch(self, rows: pd.DataFrame) -> pd.DataFrame:
        if rows.empty:
            raise ValueError("Cannot predict an empty dataframe.")
        work = rows.copy()
        for target in TARGETS:
            if target not in work.columns:
                work[target] = 0
        X, _ = split_features_target(work, self.target)
        X = prepare_clinical_features(X, dataset_name="RISK_COPILOT_BATCH")
        Xp = self.preprocessor.transform(X)
        raw = self.model.predict_proba(Xp)[:, 1]
        calibrated = self.calibrator.predict_proba(Xp)[:, 1]
        predicted = (calibrated >= self.threshold).astype(int)
        _, sets_raw = self.conformal.predict_set(Xp)
        sets = np.asarray(sets_raw, dtype=bool)
        if sets.ndim == 3:
            sets = sets[:, :, 0]
        decoded = []
        for i in range(len(rows)):
            included = np.flatnonzero(sets[i]).astype(int).tolist()
            if included == []:   
                state = "EMPTY_SET"
            elif included == [0]: state = "CERTAIN_NEGATIVE"
            elif included == [1]: state = "CERTAIN_POSITIVE"
            elif included == [0, 1]: state = "AMBIGUOUS"
            else: state = "INVALID"
            decoded.append((tuple(included), state))
        return pd.DataFrame({
            "RAW_PROBABILITY": raw.astype(float),
            "CALIBRATED_PROBABILITY": calibrated.astype(float),
            "SELECTED_THRESHOLD": self.threshold,
            "PREDICTED_CLASS": predicted.astype(int),
            "CONFORMAL_SET": [x[0] for x in decoded],
            "UNCERTAINTY_STATE": [x[1] for x in decoded],
            "MODEL_VERSION": MODEL_VERSION,
        }, index=rows.index)

    def predict(self, row: pd.DataFrame):
        _, Xp = self.prepare(row)
        raw = float(self.model.predict_proba(Xp)[0, 1])
        calibrated = float(self.calibrator.predict_proba(Xp)[0, 1])
        predicted_class = int(calibrated >= self.threshold)
        _, prediction_set = self.conformal.predict_set(Xp)
        conformal_set, uncertainty_state = self._decode_set(prediction_set)

        return EndpointPrediction(
            endpoint=self.target,
            raw_probability=raw,
            calibrated_probability=calibrated,
            threshold=self.threshold,
            predicted_class=predicted_class,
            conformal_set=conformal_set,
            uncertainty_state=uncertainty_state,
            model_version=MODEL_VERSION,
            conformal_version=MODEL_VERSION,
            coverage_target=CONFORMAL_CONFIDENCE,
        )


def _num(row: pd.DataFrame, *names: str) -> float | None:
    for name in names:
        if name in row.columns:
            value = pd.to_numeric(row.iloc[0][name], errors="coerce")
            if pd.notna(value):
                return float(value)
    return None


def _bool_value(row: pd.DataFrame, *names: str) -> bool | None:
    for name in names:
        if name in row.columns and pd.notna(row.iloc[0][name]):
            value = row.iloc[0][name]
            if isinstance(value, str):
                if value.strip().lower() in {"1", "true", "yes", "y"}: return True
                if value.strip().lower() in {"0", "false", "no", "n"}: return False
            return bool(value)
    return None


def build_clinical_context(row: pd.DataFrame, indication: str = DEFAULT_INDICATION) -> ClinicalContext:
    cycle = int(_num(row, "CYCLE") or 0)
    flags: list[str] = []
    # Missingness is allowed by the ML preprocessor, but should remain visible to the Copilot.
    important = ["CYCLE", "PLAT", "ANC", "ALT", "AST", "BILI"]
    missing = [c for c in important if c in row.columns and pd.isna(row.iloc[0][c])]
    if missing:
        flags.append("MISSING_CLINICAL_VALUES:" + ",".join(missing))

    return ClinicalContext(
        cycle=cycle,
        treatment_given=_bool_value(row, "TREATMENT_GIVEN"),
        dose_delay=_bool_value(row, "DOSE_DELAY"),
        dose_intensity=_num(row, "DOSE_INTENSITY"),
        cumulative_dose=_num(row, "CUM_DOSE", "PREV_CUM_DOSE"),
        current_anc=_num(row, "ANC"),
        current_platelets=_num(row, "PLAT"),
        current_alt=_num(row, "ALT"),
        current_ast=_num(row, "AST"),
        current_bilirubin=_num(row, "BILI"),
        previous_max_ctcae=_num(row, "PREV_MAX_CTCAE"),
        previous_n_ae=int(_num(row, "PREV_N_AE")) if _num(row, "PREV_N_AE") is not None else None,
        data_quality_flags=tuple(flags),
    )


def build_label_context(row: pd.DataFrame, clinical: ClinicalContext, indication: str = DEFAULT_INDICATION) -> LabelContext:
    platelet = clinical.current_platelets
    # Dataset platelet units are 10^9/L (e.g. 92), while label rules use /mm^3.
    platelet_count = None if platelet is None else (platelet * 1000.0 if abs(platelet) < 1000 else platelet)
    return LabelContext(
        cycle=clinical.cycle,
        platelet_count=platelet_count,
        anc=clinical.current_anc,
        ast=clinical.current_ast,
        alt=clinical.current_alt,
        total_bilirubin=clinical.current_bilirubin,
        ast_uln_multiple=_num(row, "AST_ULN"),
        alt_uln_multiple=_num(row, "ALT_ULN"),
        bilirubin_uln_multiple=_num(row, "BILI_ULN"),
        lvef=_num(row, "LVEF"),
        baseline_lvef=_num(row, "LVEFBL"),
        symptomatic_chf=_bool_value(row, "SYMPTOMATIC_CHF"),
        confirmed_dili=_bool_value(row, "CONFIRMED_DILI"),
        confirmed_nrh=_bool_value(row, "CONFIRMED_NRH"),
        indication=indication,
    )


def _shap_summary(engine: "RiskCopilotEngine", row: pd.DataFrame, target: str) -> dict[str, Any]:
    try:
        from src.ml.risk.patient_shap import (
            prepare_train_background, build_explainer,
            calculate_patient_shap, build_shap_table,
        )
        runner = engine.runners[target]
        X, Xp = runner.prepare(row)
        _, background = prepare_train_background(target)
        explainer = build_explainer(runner.model, background)
        names = list(runner.preprocessor.get_feature_names_out())
        values, base = calculate_patient_shap(explainer, Xp, names)
        table = build_shap_table(Xp, names, values).head(10)
        return {
            "endpoint": target,
            "base_value": float(base),
            "top_features": table[["Rank", "Feature", "Feature_Value", "SHAP_Value", "Direction"]].to_dict("records"),
            "note": "SHAP values are model attributions, not causal effects or treatment recommendations.",
        }
    except Exception as exc:
        return {"endpoint": target, "error": f"SHAP unavailable: {type(exc).__name__}: {exc}"}


class RiskCopilotEngine:
    """Frozen v1.2.0 ensemble: XGBoost -> calibration/threshold -> conformal -> policy -> FDA rules."""

    def __init__(self, indication: str = DEFAULT_INDICATION):
        self.indication = indication
        self.runners = {target: FrozenEndpointRunner(target) for target in TARGETS}

    def assess_row(
        self,
        row: pd.DataFrame,
        *,
        patient_id: str | None = None,
        include_shap: bool = False,
    ) -> dict[str, Any]:
        if len(row) != 1:
            raise ValueError("Risk Copilot expects exactly one patient-cycle row.")
        patient_id = patient_id or str(row.iloc[0].get("USUBJID", "UNKNOWN"))
        context = build_clinical_context(row, self.indication)

        predictions = tuple(self.runners[target].predict(row) for target in TARGETS)
        assessments = [assess_endpoint(p) for p in predictions]
        overall = determine_overall_risk(assessments)
        review = determine_review_status(overall, assessments, context.data_quality_flags)

        label_context = build_label_context(row, context, self.indication)
        label_decision = build_label_decision(label_context)
        label_dict = label_decision_to_dict(label_decision)
        if label_decision.human_review_required and review == "ROUTINE_REVIEW":
            review = "REVIEW_RECOMMENDED"

        signals = []
        for a, p in zip(assessments, predictions):
            if a.status == "POSITIVE":
                signals.append(f"{p.endpoint}: positive model signal with calibrated probability {p.calibrated_probability:.4f} >= threshold {p.threshold:.4f}.")
            elif a.status == "UNCERTAIN":
                signals.append(f"{p.endpoint}: conformal prediction is ambiguous at {p.coverage_target:.0%} target coverage.")
        if label_decision.human_review_required:
            signals.append("FDA-label rules require human review for the supplied clinical context.")

        result = {
            "patient_id": patient_id,
            "cycle": context.cycle,
            "model_version": MODEL_VERSION,
            "copilot_version": COPILOT_VERSION,
            "overall_risk_level": overall,
            "review_status": review,
            "endpoint_predictions": [asdict(p) for p in predictions],
            "endpoint_assessments": [asdict(a) for a in assessments],
            "uncertainty_summary": {p.endpoint: p.uncertainty_state for p in predictions},
            "risk_signals": signals,
            "clinical_context": asdict(context),
            "fda_label_decision": label_dict,
            "data_quality_flags": list(context.data_quality_flags),
            "limitations": [
                "Simulated clinical-trial data; not real-world clinical validation.",
                "Rare endpoints have limited positive-event counts.",
                "Conformal coverage was evaluated on repeated patient-cycle observations and depends on the method's exchangeability assumptions.",
                "The Copilot is research/demo decision support and is not a prescribing instruction.",
                "SHAP explanations are not causal explanations.",
            ],
            "intended_use": "Research and demonstration only; not for clinical decision making.",
            "clinical_action_taken": False,
        }
        if include_shap:
            result["patient_shap"] = {target: _shap_summary(self, row, target) for target in TARGETS}
        return result

    def assess_test_patient(self, patient_id: str, cycle: int, include_shap: bool = True) -> dict[str, Any]:
        path = ML_DATA / "test_final.csv"
        df = pd.read_csv(path)
        matches = df[(df["USUBJID"].astype(str) == str(patient_id)) & (pd.to_numeric(df["CYCLE"]) == int(cycle))]
        if len(matches) != 1:
            raise ValueError(f"Expected one test patient-cycle, found {len(matches)}")
        return self.assess_row(matches.iloc[[0]], patient_id=patient_id, include_shap=include_shap)


def save_assessment(result: dict[str, Any], path: Path | None = None) -> Path:
    path = path or (REPORTS_DIR / "risk_copilot" / f"{result['patient_id']}_cycle_{result['cycle']}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return path


