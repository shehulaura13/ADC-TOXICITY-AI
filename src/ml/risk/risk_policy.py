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
    """
    Interpretation of one governed endpoint prediction.

    This policy deliberately does not define treatment actions.
    """

    endpoint: str

    status: EndpointRiskStatus

    rationale: str


def assess_endpoint(
    prediction: EndpointPrediction,
) -> EndpointAssessment:
    """
    Convert an endpoint model output into a research risk status.

    Decision hierarchy:

        1. Invalid / unsupported uncertainty -> UNAVAILABLE
        2. Ambiguous conformal set           -> UNCERTAIN
        3. Singleton positive set            -> POSITIVE
        4. Singleton negative set            -> NEGATIVE

    Note:
        The conformal result is not overridden by the probability
        alone. This makes uncertainty explicit.
    """

    if (
        prediction.uncertainty_state
        == "INVALID"
    ):

        return EndpointAssessment(
            endpoint=prediction.endpoint,

            status="UNAVAILABLE",

            rationale=(
                "The conformal prediction artifact returned "
                "an invalid prediction set."
            ),
        )

    if (
        prediction.uncertainty_state
        == "AMBIGUOUS"
    ):

        return EndpointAssessment(
            endpoint=prediction.endpoint,

            status="UNCERTAIN",

            rationale=(
                "Both binary classes remain in the conformal "
                "prediction set at the configured confidence level."
            ),
        )

    if (
        prediction.uncertainty_state
        == "CERTAIN_POSITIVE"
    ):

        return EndpointAssessment(
            endpoint=prediction.endpoint,

            status="POSITIVE",

            rationale=(
                "The calibrated probability exceeds the "
                "endpoint-specific development threshold and "
                "the conformal prediction set contains only "
                "the positive class."
            ),
        )

    if (
        prediction.uncertainty_state
        == "CERTAIN_NEGATIVE"
    ):

        return EndpointAssessment(
            endpoint=prediction.endpoint,

            status="NEGATIVE",

            rationale=(
                "The calibrated probability is below the "
                "endpoint-specific development threshold and "
                "the conformal prediction set contains only "
                "the negative class."
            ),
        )

    return EndpointAssessment(
        endpoint=prediction.endpoint,

        status="UNAVAILABLE",

        rationale=(
            "Endpoint uncertainty state could not be interpreted."
        ),
    )


def determine_overall_risk(
    endpoint_assessments: list[
        EndpointAssessment
    ],
) -> OverallRiskLevel:
    """
    Determine an overall research-oriented risk category.

    Important:
        This is deliberately conservative and non-clinical.

        It does not prescribe treatment.

    Logic:

        Any positive endpoint
            -> HIGH

        No positive endpoint but one or more uncertain endpoints
            -> UNCERTAIN

        Otherwise
            -> LOW
    """

    if not endpoint_assessments:

        return "UNAVAILABLE"

    statuses = {
        assessment.status
        for assessment in endpoint_assessments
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
    """
    Determine the level of human review recommended by the Copilot.

    This is a research/demo workflow status.

    It is NOT an FDA-label treatment recommendation.
    """

    if overall_risk == "UNAVAILABLE":

        return "INSUFFICIENT_INFORMATION"

    if data_quality_flags:

        if overall_risk == "HIGH":
            return "REVIEW_REQUIRED"

        return "REVIEW_RECOMMENDED"

    if overall_risk == "HIGH":

        return "REVIEW_REQUIRED"

    if overall_risk == "UNCERTAIN":

        return "REVIEW_RECOMMENDED"

    return "ROUTINE_REVIEW"

