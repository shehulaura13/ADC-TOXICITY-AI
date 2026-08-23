from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from src.ml.risk.risk_policy import (
    EndpointAssessment,
    assess_endpoint,
    determine_overall_risk,
    determine_review_status,
)

from src.ml.risk.types import (
    ClinicalContext,
    EndpointPrediction,
    RiskAssessment,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

COPILOT_VERSION = "v1.0.0"

SUPPORTED_ENDPOINTS = (
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
)

MODEL_VERSION = "v1.1.0"


# =============================================================================
# ENDPOINT LABELS
# =============================================================================

ENDPOINT_LABELS = {
    "NEXT_ANY_G3": (
        "Any Grade ≥3 toxicity"
    ),

    "NEXT_ANC_G3": (
        "Grade ≥3 ANC toxicity"
    ),

    "NEXT_PLT_G3": (
        "Grade ≥3 platelet toxicity"
    ),

    "NEXT_LIVER_G3": (
        "Grade ≥3 liver toxicity"
    ),
}


# =============================================================================
# VALIDATION
# =============================================================================

def validate_predictions(
    predictions: Iterable[
        EndpointPrediction
    ],
) -> tuple[EndpointPrediction, ...]:
    """
    Validate the four endpoint predictions before orchestration.
    """

    predictions = tuple(
        predictions
    )

    if not predictions:

        raise ValueError(
            "No endpoint predictions were supplied."
        )

    endpoint_names = [
        prediction.endpoint
        for prediction in predictions
    ]

    unknown = (
        set(endpoint_names)
        - set(SUPPORTED_ENDPOINTS)
    )

    if unknown:

        raise ValueError(
            f"Unsupported endpoint(s): {sorted(unknown)}"
        )

    duplicated = {
        endpoint
        for endpoint in endpoint_names
        if endpoint_names.count(endpoint) > 1
    }

    if duplicated:

        raise ValueError(
            f"Duplicate endpoint prediction(s): "
            f"{sorted(duplicated)}"
        )

    missing = (
        set(SUPPORTED_ENDPOINTS)
        - set(endpoint_names)
    )

    if missing:

        raise ValueError(
            f"Missing endpoint prediction(s): "
            f"{sorted(missing)}"
        )

    model_versions = {
        prediction.model_version
        for prediction in predictions
    }

    if model_versions != {
        MODEL_VERSION
    }:

        raise ValueError(
            "Endpoint model versions are inconsistent: "
            f"{sorted(model_versions)}"
        )

    return predictions


# =============================================================================
# RISK SIGNALS
# =============================================================================

def generate_risk_signals(
    assessments: list[
        EndpointAssessment
    ],
    predictions: tuple[
        EndpointPrediction,
        ...
    ],
    context: ClinicalContext,
) -> tuple[str, ...]:
    """
    Produce human-readable, auditable risk signals.

    These are evidence statements derived from model outputs
    and explicitly supplied context.

    They are NOT causal claims.
    """

    signals: list[str] = []

    assessment_by_endpoint = {
        assessment.endpoint: assessment
        for assessment in assessments
    }

    prediction_by_endpoint = {
        prediction.endpoint: prediction
        for prediction in predictions
    }

    # -------------------------------------------------------------------------
    # Endpoint signals
    # -------------------------------------------------------------------------

    for endpoint in SUPPORTED_ENDPOINTS:

        assessment = (
            assessment_by_endpoint[
                endpoint
            ]
        )

        prediction = (
            prediction_by_endpoint[
                endpoint
            ]
        )

        label = (
            ENDPOINT_LABELS[
                endpoint
            ]
        )

        if assessment.status == "POSITIVE":

            signals.append(
                (
                    f"{label}: model output exceeds the "
                    f"endpoint-specific development threshold "
                    f"({prediction.calibrated_probability:.3f} "
                    f">= {prediction.threshold:.3f}) and the "
                    f"90% conformal prediction set is "
                    f"singleton-positive."
                )
            )

        elif assessment.status == "UNCERTAIN":

            signals.append(
                (
                    f"{label}: conformal prediction is "
                    f"ambiguous at the configured confidence "
                    f"level; both classes remain plausible "
                    f"under the conformal procedure."
                )
            )

    # -------------------------------------------------------------------------
    # Clinical context signals
    #
    # These are NOT label decisions.
    # -------------------------------------------------------------------------

    if (
        context.dose_delay
        is True
    ):

        signals.append(
            "A dose delay is present in the supplied cycle context."
        )

    if (
        context.treatment_given
        is False
    ):

        signals.append(
            "No treatment administration is recorded for the "
            "supplied cycle."
        )

    if (
        context.current_platelets
        is not None
        and context.current_platelets < 100
    ):

        signals.append(
            (
                "Current platelet count is below 100 "
                "in the supplied simulated dataset context."
            )
        )

    if (
        context.current_anc
        is not None
        and context.current_anc < 1.5
    ):

        signals.append(
            (
                "Current ANC is below 1.5 in the supplied "
                "simulated dataset context."
            )
        )

    if (
        context.previous_max_ctcae
        is not None
        and context.previous_max_ctcae >= 3
    ):

        signals.append(
            (
                "The supplied longitudinal context indicates "
                "previous Grade ≥3 toxicity burden."
            )
        )

    # -------------------------------------------------------------------------
    # Data quality
    # -------------------------------------------------------------------------

    if context.data_quality_flags:

        signals.append(
            (
                "Data-quality flags are present and should "
                "be reviewed before interpreting the risk profile."
            )
        )

    return tuple(
        signals
    )


# =============================================================================
# LIMITATIONS
# =============================================================================

def build_limitations(
    predictions: tuple[
        EndpointPrediction,
        ...
    ],
) -> tuple[str, ...]:
    """
    Attach explicit limitations to every Copilot assessment.

    These limitations are central to the simulated nature of the project.
    """

    limitations = [
        (
            "The underlying dataset is simulated clinical-trial data "
            "rather than a real-world Kadcyla clinical dataset."
        ),

        (
            "The predictive models estimate next-cycle Grade ≥3 toxicity "
            "risk and are not validated treatment recommendations."
        ),

        (
            "Conformal coverage is an empirical property evaluated "
            "under the assumptions of the selected conformal method; "
            "the patient-cycle data contain repeated observations "
            "within patients."
        ),

        (
            "Rare endpoints, particularly ANC and liver toxicity, "
            "have limited positive-event counts and therefore greater "
            "uncertainty in endpoint-level performance estimates."
        ),

        (
            "Model outputs should not be interpreted as causal effects."
        ),

        (
            "The Risk Copilot does not replace clinician judgment, "
            "product labeling, institutional protocols, or prospective "
            "clinical validation."
        ),
    ]

    return tuple(
        limitations
    )


# =============================================================================
# MAIN COPILOT
# =============================================================================

def assess_patient(
    patient_id: str,
    context: ClinicalContext,
    predictions: Iterable[
        EndpointPrediction
    ],
) -> RiskAssessment:
    """
    Generate a structured research-oriented patient risk assessment.

    Workflow:

        validated model outputs
                 ↓
        endpoint interpretation
                 ↓
        uncertainty aggregation
                 ↓
        risk signals
                 ↓
        review status
                 ↓
        structured RiskAssessment

    This function performs NO model inference.
    Model inference belongs to the future unified inference service.
    """

    if not patient_id:

        raise ValueError(
            "patient_id must not be empty."
        )

    predictions = validate_predictions(
        predictions
    )

    if context.cycle < 0:

        raise ValueError(
            "cycle must be >= 0."
        )

    # -------------------------------------------------------------------------
    # Endpoint assessment
    # -------------------------------------------------------------------------

    endpoint_assessments = [
        assess_endpoint(
            prediction
        )
        for prediction in predictions
    ]

    # -------------------------------------------------------------------------
    # Overall research risk level
    # -------------------------------------------------------------------------

    overall_risk = (
        determine_overall_risk(
            endpoint_assessments
        )
    )

    # -------------------------------------------------------------------------
    # Review status
    # -------------------------------------------------------------------------

    review_status = (
        determine_review_status(
            overall_risk=overall_risk,

            endpoint_assessments=(
                endpoint_assessments
            ),

            data_quality_flags=(
                context.data_quality_flags
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Uncertainty summary
    # -------------------------------------------------------------------------

    uncertainty_summary = {
        prediction.endpoint: (
            prediction.uncertainty_state
        )
        for prediction in predictions
    }

    # -------------------------------------------------------------------------
    # Evidence signals
    # -------------------------------------------------------------------------

    risk_signals = (
        generate_risk_signals(
            assessments=(
                endpoint_assessments
            ),

            predictions=predictions,

            context=context,
        )
    )

    # -------------------------------------------------------------------------
    # Limitations
    # -------------------------------------------------------------------------

    limitations = (
        build_limitations(
            predictions
        )
    )

    # -------------------------------------------------------------------------
    # Construct result
    # -------------------------------------------------------------------------

    return RiskAssessment(
        patient_id=patient_id,

        cycle=context.cycle,

        overall_risk_level=(
            overall_risk
        ),

        review_status=(
            review_status
        ),

        endpoint_predictions=(
            predictions
        ),

        uncertainty_summary=(
            uncertainty_summary
        ),

        risk_signals=risk_signals,

        data_quality_flags=(
            context.data_quality_flags
        ),

        limitations=limitations,

        model_version=MODEL_VERSION,

        copilot_version=COPILOT_VERSION,
    )


# =============================================================================
# SERIALIZATION
# =============================================================================

def risk_assessment_to_dict(
    assessment: RiskAssessment,
) -> dict:
    """
    Convert the typed RiskAssessment into a JSON-compatible dictionary.

    This is the format eventually consumed by FastAPI.
    """

    payload = asdict(
        assessment
    )

    # Convert tuple-based endpoint objects into explicit dictionaries.
    payload[
        "endpoint_predictions"
    ] = [
        asdict(
            prediction
        )
        for prediction in (
            assessment.endpoint_predictions
        )
    ]

    return payload


def risk_assessment_to_json(
    assessment: RiskAssessment,
) -> str:
    """
    Serialize a RiskAssessment for logging/API transport.
    """

    import json

    return json.dumps(
        risk_assessment_to_dict(
            assessment
        ),
        indent=2,
    )
