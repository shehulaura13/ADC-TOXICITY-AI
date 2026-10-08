from __future__ import annotations

import json
from dataclasses import asdict
from typing import Iterable

from src.ml.risk.ensemble import RiskCopilotEngine, COPILOT_VERSION, TARGETS
from src.ml.risk.risk_policy import assess_endpoint, determine_overall_risk, determine_review_status
from src.ml.risk.types import ClinicalContext, EndpointPrediction, RiskAssessment
from src.utils.config import MODEL_VERSION


def validate_predictions(predictions: Iterable[EndpointPrediction]) -> tuple[EndpointPrediction, ...]:
    predictions = tuple(predictions)
    names = [p.endpoint for p in predictions]
    if set(names) != set(TARGETS) or len(names) != len(TARGETS):
        raise ValueError(f"Expected exactly one prediction for each endpoint: {TARGETS}")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate endpoint predictions supplied.")
    versions = {p.model_version for p in predictions}
    if versions != {MODEL_VERSION}:
        raise ValueError(f"Endpoint model versions are inconsistent: {sorted(versions)}")
    return predictions


def assess_patient(
    patient_id: str,
    context: ClinicalContext,
    predictions: Iterable[EndpointPrediction],
) -> RiskAssessment:
    predictions = validate_predictions(predictions)
    assessments = [assess_endpoint(p) for p in predictions]
    overall = determine_overall_risk(assessments)
    review = determine_review_status(overall, assessments, context.data_quality_flags)
    return RiskAssessment(
        patient_id=patient_id,
        cycle=context.cycle,
        overall_risk_level=overall,
        review_status=review,
        endpoint_predictions=predictions,
        uncertainty_summary={p.endpoint: p.uncertainty_state for p in predictions},
        risk_signals=tuple(
            f"{p.endpoint}: {a.status}"
            for p, a in zip(predictions, assessments)
        ),
        data_quality_flags=context.data_quality_flags,
        limitations=(
            "Simulated clinical-trial data.",
            "Research/demo only; not a clinical decision or prescribing instruction.",
            "SHAP values are model attributions and not causal explanations.",
        ),
        model_version=MODEL_VERSION,
        copilot_version=COPILOT_VERSION,
    )


def risk_assessment_to_dict(assessment: RiskAssessment) -> dict:
    return asdict(assessment)


def risk_assessment_to_json(assessment: RiskAssessment) -> str:
    return json.dumps(risk_assessment_to_dict(assessment), indent=2, default=str)


__all__ = [
    "RiskCopilotEngine",
    "assess_patient",
    "risk_assessment_to_dict",
    "risk_assessment_to_json",
    "COPILOT_VERSION",
]


