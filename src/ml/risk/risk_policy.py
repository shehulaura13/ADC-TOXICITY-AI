from __future__ import annotations

from dataclasses import dataclass

from src.ml.risk.types import EndpointPrediction, EndpointRiskStatus, OverallRiskLevel, ReviewStatus


@dataclass(frozen=True)
class EndpointAssessment:
    endpoint: str
    status: EndpointRiskStatus
    rationale: str


def assess_endpoint(prediction: EndpointPrediction) -> EndpointAssessment:
    state = prediction.uncertainty_state
    if state == "INVALID":
        return EndpointAssessment(prediction.endpoint, "UNAVAILABLE", "Conformal artifact returned an invalid prediction set.")
    if state == "AMBIGUOUS":
        return EndpointAssessment(prediction.endpoint, "UNCERTAIN", "Both classes remain in the conformal prediction set at the configured confidence level.")

    expected = (1,) if state == "CERTAIN_POSITIVE" else (0,)
    if tuple(prediction.conformal_set) != expected:
        return EndpointAssessment(prediction.endpoint, "UNAVAILABLE", "Conformal state and prediction set are internally inconsistent.")

    if state == "CERTAIN_POSITIVE" and prediction.predicted_class == 1:
        return EndpointAssessment(prediction.endpoint, "POSITIVE", "Calibrated probability meets the frozen endpoint threshold and conformal prediction is singleton-positive.")
    if state == "CERTAIN_NEGATIVE" and prediction.predicted_class == 0:
        return EndpointAssessment(prediction.endpoint, "NEGATIVE", "Calibrated probability is below the frozen endpoint threshold and conformal prediction is singleton-negative.")

    return EndpointAssessment(prediction.endpoint, "UNAVAILABLE", "Calibrated threshold classification and conformal state disagree.")


def determine_overall_risk(assessments: list[EndpointAssessment]) -> OverallRiskLevel:
    if not assessments:
        return "UNAVAILABLE"
    statuses = {a.status for a in assessments}
    if "UNAVAILABLE" in statuses:
        return "UNAVAILABLE"
    if "POSITIVE" in statuses:
        return "HIGH"
    if "UNCERTAIN" in statuses:
        return "UNCERTAIN"
    return "LOW"


def determine_review_status(
    overall_risk: OverallRiskLevel,
    endpoint_assessments: list[EndpointAssessment],
    data_quality_flags: tuple[str, ...],
) -> ReviewStatus:
    if overall_risk == "UNAVAILABLE":
        return "INSUFFICIENT_INFORMATION"
    if overall_risk == "HIGH":
        return "REVIEW_REQUIRED"
    if overall_risk == "UNCERTAIN":
        return "REVIEW_RECOMMENDED"
    if data_quality_flags:
        return "REVIEW_RECOMMENDED"
    return "ROUTINE_REVIEW"



