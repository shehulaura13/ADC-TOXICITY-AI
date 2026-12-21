from __future__ import annotations

from dataclasses import dataclass

from src.ml.risk.types import (
    EndpointPrediction,
    EndpointRiskStatus,
    OverallRiskLevel,
    ReviewStatus,
)


@dataclass(frozen=True)
class EndpointAssessment:

    endpoint: str
    status: EndpointRiskStatus
    rationale: str


def assess_endpoint(
    prediction: EndpointPrediction,
) -> EndpointAssessment:

    state = (
        prediction.uncertainty_state
    )

    # --------------------------------------------------------
    # Empty conformal set
    # --------------------------------------------------------

    if state == "EMPTY_SET":

        return EndpointAssessment(
            endpoint=prediction.endpoint,
            status="UNAVAILABLE",
            rationale=(
                "The conformal procedure returned an empty "
                "prediction set at the configured coverage "
                "level. Human review is required."
            ),
        )

    # --------------------------------------------------------
    # Ambiguous conformal set
    # --------------------------------------------------------

    if state == "AMBIGUOUS":

        return EndpointAssessment(
            endpoint=prediction.endpoint,
            status="UNCERTAIN",
            rationale=(
                "Both classes remain in the conformal "
                "prediction set."
            ),
        )

    # --------------------------------------------------------
    # Singleton positive
    # --------------------------------------------------------

    if state == "CERTAIN_POSITIVE":

        if (
            tuple(
                prediction.conformal_set
            )
            != (1,)
        ):

            return EndpointAssessment(
                endpoint=prediction.endpoint,
                status="UNAVAILABLE",
                rationale=(
                    "Conformal state and prediction set "
                    "are internally inconsistent."
                ),
            )

        if prediction.predicted_class == 1:

            return EndpointAssessment(
                endpoint=prediction.endpoint,
                status="POSITIVE",
                rationale=(
                    "Final probability exceeds the frozen "
                    "endpoint threshold and conformal output "
                    "is singleton-positive."
                ),
            )

        return EndpointAssessment(
            endpoint=prediction.endpoint,
            status="UNAVAILABLE",
            rationale=(
                "Threshold classification and conformal "
                "prediction disagree."
            ),
        )

    # --------------------------------------------------------
    # Singleton negative
    # --------------------------------------------------------

    if state == "CERTAIN_NEGATIVE":

        if (
            tuple(
                prediction.conformal_set
            )
            != (0,)
        ):

            return EndpointAssessment(
                endpoint=prediction.endpoint,
                status="UNAVAILABLE",
                rationale=(
                    "Conformal state and prediction set "
                    "are internally inconsistent."
                ),
            )

        if prediction.predicted_class == 0:

            return EndpointAssessment(
                endpoint=prediction.endpoint,
                status="NEGATIVE",
                rationale=(
                    "Final probability is below the frozen "
                    "endpoint threshold and conformal output "
                    "is singleton-negative."
                ),
            )

        return EndpointAssessment(
            endpoint=prediction.endpoint,
            status="UNAVAILABLE",
            rationale=(
                "Threshold classification and conformal "
                "prediction disagree."
            ),
        )

    raise ValueError(
        f"Unsupported uncertainty state: {state}"
    )


def determine_overall_risk(
    assessments: list[EndpointAssessment],
) -> OverallRiskLevel:

    if not assessments:
        return "UNAVAILABLE"

    statuses = {
        assessment.status
        for assessment
        in assessments
    }

    if "UNAVAILABLE" in statuses:
        return "UNAVAILABLE"

    if "POSITIVE" in statuses:
        return "HIGH"

    if "UNCERTAIN" in statuses:
        return "UNCERTAIN"

    return "LOW"


def determine_review_status(
    overall_risk: OverallRiskLevel,
    endpoint_assessments: list[
        EndpointAssessment
    ],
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



